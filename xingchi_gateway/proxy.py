"""Mixin proxy dan streaming untuk GatewayHandler.

Meneruskan request ke upstream, menerjemahkan respons, dan mengalirkan SSE,
serta mencatat dump debug dan statistik usage bila diaktifkan.
Tidak memilih rute atau memeriksa auth gateway.
"""

from __future__ import annotations

import http.client
import json
import sys
import time

from . import compaction, debugdump, stats
from .config import DEFAULT_MODEL
from .handler_io import RequestBodyTooLarge, close_quietly, sanitize_json_body
from .translate import (
    ChatStreamState,
    strip_instructions,
    stream_closed_chunk,
    stream_done_chunk,
    translate_chat_request,
    translate_responses_to_chat,
)
from .upstream import (
    UpstreamFailure,
    parse_error_body,
    read_stream_response,
    request_upstream,
)

MODELS_FALLBACK = {
    "object": "list",
    "data": [
        {
            "id": DEFAULT_MODEL,
            "object": "model",
            "owned_by": "xingchi",
        }
    ],
}

_READ_ERRORS = (http.client.HTTPException, http.client.IncompleteRead, OSError)

def _tokens(usage, prompt_key: str, completion_key: str):
    if not isinstance(usage, dict):
        return None, None
    prompt = usage.get(prompt_key)
    completion = usage.get(completion_key)
    return (
        prompt if isinstance(prompt, int) else None,
        completion if isinstance(completion, int) else None,
    )

class RequestTrace:
    """State observasi satu request model: konteks rute, id dump, waktu, token."""

    def __init__(self, config, context: dict):
        self.config = config
        self.context = context
        self.dump_id = (
            debugdump.new_dump_id() if debugdump.dump_enabled(config) else ""
        )
        self.max_body = debugdump.max_body(config)
        self.sse = (
            debugdump.StreamAccumulator(self.max_body) if self.dump_id else None
        )
        self.started = time.monotonic()
        self.model = ""
        self.stream = False
        self.prompt_tokens = None
        self.completion_tokens = None

class ProxyMixin:
    """Potongan handler yang berbicara ke upstream."""

    def _log_event(self, message: str) -> None:
        sys.stderr.write(f"{message}\n")

    def _resolve_candidates(
        self, api_key: str | None = None, candidates: list[dict] | None = None
    ) -> list[dict] | None:
        if candidates:
            return candidates
        if isinstance(api_key, str) and api_key:
            return [{"id": "", "secret": api_key, "label": ""}]
        env_key = getattr(self.config, "api_key", "")
        if isinstance(env_key, str) and env_key:
            return [{"id": "", "secret": env_key, "label": "env"}]
        self.send_error_body(
            503,
            "key_store",
            "no_upstream_key",
            "No upstream key configured",
        )
        return None

    def _failover_cooldown(self, status: int) -> float | None:
        if status == 429:
            return self.config.key_cooldown_seconds
        if status == 401:
            return max(self.config.key_cooldown_seconds, 300.0)
        return None

    def _mark_key_healthy(self, candidate: dict) -> None:
        key_id = candidate.get("id")
        keystore = getattr(self.server, "keystore", None)
        if key_id and keystore is not None:
            keystore.mark_key_healthy(key_id)

    def _mark_key_failed(self, candidate: dict, cooldown: float) -> None:
        key_id = candidate.get("id")
        keystore = getattr(self.server, "keystore", None)
        if key_id and keystore is not None:
            keystore.mark_key_failed(key_id, cooldown)

    def open_with_failover(
        self,
        method: str,
        path: str,
        body: bytes | None,
        candidates: list[dict],
        trace: RequestTrace | None = None,
    ):
        """Buka upstream dengan failover key grup saat 429/401/403."""
        last_failure = None
        total = len(candidates)
        for index, candidate in enumerate(candidates):
            secret = candidate.get("secret", "")
            if trace is not None:
                label = candidate.get("label")
                if isinstance(label, str) and label:
                    trace.context["key_label"] = label
                if body is not None:
                    self.dump_upstream(trace, secret, path, body)
            try:
                response = request_upstream(
                    self.config, method, path, body, api_key=secret
                )
                status = response.status
                content_type = response.headers.get(
                    "Content-Type", "application/json"
                )
                if status < 400:
                    self._mark_key_healthy(candidate)
                    return response, status, content_type, None
                try:
                    error_body = response.read()
                except _READ_ERRORS:
                    error_body = b""
                response.close()
                message, code = parse_error_body(error_body)
                failure = UpstreamFailure(status, code, message)
            except UpstreamFailure as exc:
                failure = exc
            except _READ_ERRORS:
                failure = UpstreamFailure(
                    502,
                    "upstream_unreachable",
                    "Upstream unreachable",
                    error_type="upstream_unreachable",
                )

            last_failure = failure
            cooldown = self._failover_cooldown(failure.status)
            if cooldown is not None:
                self._mark_key_failed(candidate, cooldown)
                if index + 1 < total:
                    route = trace.context["route"] if trace is not None else path
                    next_cand = candidates[index + 1]
                    next_label = next_cand.get("label") or f"idx:{index + 1}"
                    self._log_event(
                        f"FAILOVER {route} status={failure.status} next={next_label}"
                    )
                    continue
            break

        return None, None, None, last_failure

    def proxy_models(
        self, api_key: str | None = None, candidates: list[dict] | None = None
    ) -> None:
        resolved = self._resolve_candidates(api_key, candidates)
        if resolved is None:
            return
        response, status, content_type, failure = self.open_with_failover(
            "GET", "/v1/models", None, resolved
        )
        if response is None:
            if failure is not None and failure.error_type == "upstream_error":
                self.send_failure(failure)
                return
            self.send_json(502, MODELS_FALLBACK)
            return

        try:
            body = response.read()
        except _READ_ERRORS:
            self.send_network_error()
            return
        finally:
            close_quietly(response)

        self.send_raw(status, content_type, body)

    def request_context(self, endpoint: str) -> dict:
        context = getattr(self, "_proxy_context", None)
        if not isinstance(context, dict):
            context = {}
        label = context.get("key_label")
        return {
            "group": context.get("group") or "default",
            "key_label": label if isinstance(label, str) else "env",
            "endpoint": context.get("endpoint") or endpoint,
            "route": self.request_path(),
        }

    def start_trace(self, endpoint: str) -> RequestTrace:
        return RequestTrace(self.config, self.request_context(endpoint))

    def finish_trace(self, trace: RequestTrace) -> None:
        duration = time.monotonic() - trace.started
        stats.record(trace.config, {
            "ts": debugdump.utc_now(),
            "route": trace.context["route"],
            "group": trace.context["group"],
            "endpoint": trace.context["endpoint"],
            "model": trace.model,
            "status": getattr(self, "_response_status", None),
            "stream": trace.stream,
            "duration_ms": int(duration * 1000),
            "prompt_tokens": trace.prompt_tokens,
            "completion_tokens": trace.completion_tokens,
            "key_label": trace.context["key_label"],
        })

    def dump_inbound(self, trace: RequestTrace, raw_body: bytes) -> None:
        if not trace.dump_id:
            return
        body, truncated = debugdump.body_field(raw_body, trace.max_body)
        payload = {
            "ts": debugdump.utc_now(),
            "route": trace.context["route"],
            "endpoint": trace.context["endpoint"],
            "model": trace.model,
            "body": body,
        }
        if truncated:
            payload["truncated"] = True
        debugdump.write_dump(trace.config, trace.dump_id, "inbound", payload)

    def dump_upstream(
        self, trace: RequestTrace, api_key: str | None, path: str, raw: bytes
    ) -> None:
        if not trace.dump_id:
            return
        secret = trace.config.api_key if api_key is None else api_key
        body, truncated = debugdump.body_field(raw, trace.max_body)
        payload = {
            "ts": debugdump.utc_now(),
            "route": trace.context["route"],
            "endpoint": trace.context["endpoint"],
            "model": trace.model,
            "key_label": trace.context["key_label"],
            "key_last4": secret[-4:] if isinstance(secret, str) else "",
            "path": path,
            "body": body,
        }
        if truncated:
            payload["truncated"] = True
        debugdump.write_dump(trace.config, trace.dump_id, "upstream", payload)

    def dump_response(
        self, trace: RequestTrace, body=None, stream: bool = False,
        truncated: bool = False, status: int | None = None,
    ) -> None:
        if not trace.dump_id:
            return
        if stream and trace.sse is not None:
            body = trace.sse.text()
            truncated = trace.sse.truncated
        payload = {
            "ts": debugdump.utc_now(),
            "route": trace.context["route"],
            "endpoint": trace.context["endpoint"],
            "status": (
                status
                if status is not None
                else getattr(self, "_response_status", None)
            ),
            "stream": stream,
            "body": body,
        }
        if truncated:
            payload["truncated"] = True
        debugdump.write_dump(trace.config, trace.dump_id, "response", payload)

    def dump_body(self, trace: RequestTrace, raw: bytes):
        if not trace.dump_id:
            return None, False
        return debugdump.body_field(raw, trace.max_body)

    def accumulate_sse(self, trace: RequestTrace, data: str) -> None:
        if trace.sse is not None:
            trace.sse.add(data)

    def capture_stream_usage(self, trace: RequestTrace, event: dict) -> None:
        nested = event.get("response")
        if not isinstance(nested, dict):
            nested = event
        usage = nested.get("usage")
        if isinstance(usage, dict):
            trace.prompt_tokens, trace.completion_tokens = _tokens(
                usage, "input_tokens", "output_tokens"
            )

    def _open_compacted(
        self,
        payload_obj: dict,
        raw_fallback: bytes | None,
        candidates: list[dict],
        trace: RequestTrace,
    ):
        """Kompakasi proaktif untuk payload agent, plus 1x retry saat 400 batas sesi."""
        if compaction.is_agent_payload(payload_obj):
            compacted, folded = compaction.compact_responses_body(
                payload_obj,
                max_items=self.config.max_input_items,
                mode=self.config.input_compact_mode,
                tool_max_chars=self.config.compact_tool_max_chars,
            )
            if folded > 0:
                before = len(payload_obj.get("input", []))
                after = len(compacted.get("input", []))
                self._log_event(
                    f"COMPACT proactive {trace.context['route']} {before}->{after} folded={folded}"
                )
        else:
            compacted, folded = payload_obj, 0

        if folded > 0 or raw_fallback is None:
            upstream_body = json.dumps(
                compacted, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
        else:
            upstream_body = raw_fallback

        trace.started = time.monotonic()
        response, status, content_type, failure = self.open_with_failover(
            "POST", "/v1/responses", upstream_body, candidates, trace=trace
        )
        if (
            response is None
            and failure is not None
            and self.config.input_compact_mode != "off"
            and compaction.is_input_limit_error(
                failure.status, failure.code, failure.message
            )
            and isinstance(compacted.get("input"), list)
            and len(compacted["input"]) > 10
        ):
            half = max(10, len(compacted["input"]) // 2)
            tighter_limit = (
                min(self.config.max_input_items, half)
                if self.config.max_input_items > 0
                else half
            )
            retried, folded2 = compaction.compact_responses_body(
                compacted,
                max_items=tighter_limit,
                mode=self.config.input_compact_mode,
                tool_max_chars=self.config.compact_tool_max_chars,
            )
            if folded2 > 0:
                before = len(compacted.get("input", []))
                after = len(retried.get("input", []))
                self._log_event(
                    f"COMPACT reactive {trace.context['route']} {before}->{after} folded={folded2}"
                )
                retry_body = json.dumps(
                    retried, ensure_ascii=False, separators=(",", ":")
                ).encode("utf-8")
                response, status, content_type, failure = self.open_with_failover(
                    "POST", "/v1/responses", retry_body, candidates, trace=trace
                )
        return response, status, content_type, failure

    def proxy_responses(
        self, api_key: str | None = None, candidates: list[dict] | None = None
    ) -> None:
        trace = self.start_trace("responses")
        try:
            self.forward_responses(trace, api_key, candidates)
        finally:
            self.finish_trace(trace)

    def forward_responses(
        self,
        trace: RequestTrace,
        api_key: str | None = None,
        candidates: list[dict] | None = None,
    ) -> None:
        try:
            raw_body = self.read_request_body()
        except RequestBodyTooLarge:
            self.send_payload_too_large()
            self.dump_response(trace)
            return

        parsed, valid = self.parse_json_body(raw_body)
        if not valid or parsed is None:
            self.send_invalid_json()
            self.dump_response(trace)
            return

        model = parsed.get("model")
        trace.model = model if isinstance(model, str) else ""
        self.dump_inbound(trace, raw_body)

        resolved = self._resolve_candidates(api_key, candidates)
        if resolved is None:
            self.dump_response(trace)
            return

        response, status, content_type, failure = self._open_compacted(
            parsed, raw_body, resolved, trace
        )
        if response is None:
            if failure is not None:
                self.dump_response(trace, status=failure.status)
                self.send_failure(failure)
            else:
                self.dump_response(trace, status=502)
                self.send_network_error()
            return

        try:
            if "text/event-stream" in content_type.lower():
                trace.stream = True
                self.stream_passthrough_responses(response, trace)
                return
            body = response.read()
        except _READ_ERRORS:
            response.close()
            self.send_network_error()
            return
        finally:
            close_quietly(response)

        if status == 204:
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self.end_headers()
            self.dump_response(trace)
            return

        try:
            upstream_json = json.loads(body.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            upstream_json = None
        if isinstance(upstream_json, dict):
            trace.prompt_tokens, trace.completion_tokens = _tokens(
                upstream_json.get("usage"), "input_tokens", "output_tokens"
            )

        value, truncated = self.dump_body(trace, body)
        self.dump_response(trace, body=value, truncated=truncated)
        self.send_raw(status, content_type, sanitize_json_body(body, content_type))

    def stream_passthrough_responses(
        self, response, trace: RequestTrace | None = None
    ) -> None:
        content_type = response.headers.get("Content-Type", "text/event-stream")
        self.start_sse(response.status, content_type)

        try:
            for _, data in read_stream_response(response):
                if not data:
                    continue
                if trace is not None:
                    self.accumulate_sse(trace, data)
                if data != "[DONE]":
                    try:
                        parsed = json.loads(data)
                    except json.JSONDecodeError:
                        parsed = None
                    if parsed is not None:
                        if trace is not None:
                            self.capture_stream_usage(trace, parsed)
                        data = json.dumps(
                            strip_instructions(parsed), ensure_ascii=False,
                            separators=(",", ":"),
                        )
                if not self.write_bytes(f"data: {data}\n\n".encode("utf-8")):
                    route = (
                        trace.context["route"]
                        if trace is not None
                        else self.request_path()
                    )
                    self._log_event(
                        f"STREAM_INCOMPLETE {route} reason=client_disconnected"
                    )
                    break
                self.flush_client()
        finally:
            close_quietly(response)
            if trace is not None:
                self.dump_response(trace, stream=True)

    def proxy_chat_completions(
        self, api_key: str | None = None, candidates: list[dict] | None = None
    ) -> None:
        trace = self.start_trace("chat")
        try:
            self.forward_chat_completions(trace, api_key, candidates)
        finally:
            self.finish_trace(trace)

    def forward_chat_completions(
        self,
        trace: RequestTrace,
        api_key: str | None = None,
        candidates: list[dict] | None = None,
    ) -> None:
        try:
            raw_body = self.read_request_body()
        except RequestBodyTooLarge:
            self.send_payload_too_large()
            self.dump_response(trace)
            return

        body, valid = self.parse_json_body(raw_body)
        if not valid or body is None:
            self.send_invalid_json()
            self.dump_response(trace)
            return

        model = body.get("model")
        trace.model = model if isinstance(model, str) else ""
        self.dump_inbound(trace, raw_body)

        resolved = self._resolve_candidates(api_key, candidates)
        if resolved is None:
            self.dump_response(trace)
            return

        responses_body = translate_chat_request(body)
        response, _, _, failure = self._open_compacted(
            responses_body, None, resolved, trace
        )
        if response is None:
            if failure is not None:
                self.dump_response(trace, status=failure.status)
                self.send_failure(failure)
            else:
                self.dump_response(trace, status=502)
                self.send_network_error()
            return

        if responses_body.get("stream") is True:
            trace.stream = True
            self.stream_chat_response(response, body, trace)
            return

        try:
            upstream_json_bytes = response.read()
        except _READ_ERRORS:
            self.send_network_error()
            return
        finally:
            close_quietly(response)

        try:
            upstream_json = json.loads(upstream_json_bytes.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.send_network_error()
            return
        if not isinstance(upstream_json, dict):
            self.send_network_error()
            return

        chat_payload = translate_responses_to_chat(
            upstream_json, body.get("model") or DEFAULT_MODEL
        )
        trace.prompt_tokens, trace.completion_tokens = _tokens(
            chat_payload.get("usage"), "prompt_tokens", "completion_tokens"
        )
        value, truncated = self.dump_body(trace, upstream_json_bytes)
        self.dump_response(trace, body=value, truncated=truncated)
        self.send_json(200, strip_instructions(chat_payload))

    def stream_chat_response(
        self, response, chat_request: dict, trace: RequestTrace | None = None
    ) -> None:
        state = ChatStreamState(chat_request.get("model") or DEFAULT_MODEL)
        self.start_sse()
        sent_completed = False
        disconnected = False

        route = trace.context["route"] if trace is not None else self.request_path()
        try:
            for event_name, data in read_stream_response(response):
                if not data:
                    continue
                if trace is not None:
                    self.accumulate_sse(trace, data)
                if data == "[DONE]":
                    if not sent_completed:
                        self._log_event(
                            f"STREAM_INCOMPLETE {route} reason=done_without_completed"
                        )
                        if not self.write_sse_json(stream_done_chunk(state)):
                            disconnected = True
                            break
                        sent_completed = True
                    if not self.write_done():
                        disconnected = True
                    break

                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict):
                    continue

                chunks = state.translate_event(event_name, event)
                for chunk in chunks:
                    if not self.write_sse_json(chunk):
                        disconnected = True
                        break
                if disconnected:
                    break
                event_type = event_name or event.get("type")
                if event_type in (
                    "response.completed",
                    "response.incomplete",
                    "response.failed",
                ):
                    sent_completed = True
                    if trace is not None and event_type != "response.failed":
                        self.capture_stream_usage(trace, event)
                    if not self.write_done():
                        disconnected = True
                    break
        finally:
            close_quietly(response)
            if trace is not None:
                self.dump_response(trace, stream=True)

        if disconnected and not sent_completed:
            self._log_event(f"STREAM_INCOMPLETE {route} reason=client_disconnected")
            return
        if disconnected or sent_completed:
            return
        self._log_event(f"STREAM_INCOMPLETE {route} reason=upstream_eof")
        if not self.write_sse_json(stream_closed_chunk(state)):
            return
        self.write_done()
