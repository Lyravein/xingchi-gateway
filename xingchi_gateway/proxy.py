"""Upstream proxy and streaming mixin for GatewayHandler.

Forwards requests upstream, translates responses, streams SSE, and records
debug dumps and usage stats when enabled. Does not perform routing or auth.
"""

from __future__ import annotations

import http.client
import json
import sys
import time
import uuid

from . import compaction, pruning
from .config import DEFAULT_MODEL
from .handler_io import RequestBodyTooLarge, close_quietly, sanitize_json_body
from .stream_proxy import StreamMixin
from .trace import RequestTrace, TraceMixin, _cached_tokens, _tokens
from .translate import (
    derive_prompt_cache_key,
    sanitize_tool_pairs_checked,
    strip_instructions,
    translate_chat_request,
    translate_responses_to_chat,
)
from .upstream import (
    UpstreamFailure,
    parse_error_body,
    request_upstream,
    upstream_headers,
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

# Non-secret outbound headers recorded on the trace for admin inspection.
_RECORDED_UPSTREAM_HEADERS = (
    "User-Agent",
    "originator",
    "OpenAI-Beta",
    "Accept",
    "Content-Type",
    "session_id",
)


class ProxyMixin(TraceMixin, StreamMixin):
    """Handler mixin responsible for upstream forwarding and failover."""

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
        self.send_error_body(503, "key_store", "no_upstream_key", "No upstream key configured")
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
        session_id: str | None = None,
    ):
        """Open upstream with group key failover and 429 circuit breaker."""
        limiter = getattr(self.server, "ratelimiter", None)
        last_failure = None
        skipped_cd: tuple[int, str] | None = None
        total = len(candidates)
        for index, candidate in enumerate(candidates):
            secret = candidate.get("secret", "")
            if limiter is not None:
                rem, reason = limiter.circuit_status(secret)
                if rem > 0:
                    if skipped_cd is None or rem < skipped_cd[0]:
                        skipped_cd = (rem, reason)
                    continue
            if trace is not None:
                label = candidate.get("label")
                if isinstance(label, str) and label:
                    trace.context["key_label"] = label
                if body is not None:
                    self.dump_upstream(trace, secret, path, body)
                raw_headers = upstream_headers(
                    self.config, api_key=secret, session_id=session_id, body=body
                )
                trace.upstream_headers = {
                    k: v
                    for k, v in raw_headers.items()
                    if k in _RECORDED_UPSTREAM_HEADERS and isinstance(v, str)
                }

            for attempt in range(2):
                attempt_started = time.monotonic()
                try:
                    response = request_upstream(
                        self.config, method, path, body, api_key=secret, session_id=session_id
                    )
                    status = response.status
                    content_type = response.headers.get("Content-Type", "application/json")
                    if status < 400:
                        self._mark_key_healthy(candidate)
                        if limiter is not None:
                            limiter.record_upstream_ok(secret)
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
                        502, "upstream_unreachable", "Upstream unreachable",
                        error_type="upstream_unreachable",
                    )

                elapsed = time.monotonic() - attempt_started
                retryable = (
                    failure.status in (502, 503, 504)
                    or failure.error_type == "upstream_unreachable"
                )
                if attempt == 0 and elapsed < 5.0 and retryable:
                    route = trace.context["route"] if trace is not None else path
                    self._log_event(f"RETRY {route} status={failure.status} elapsed={elapsed:.2f}s")
                    time.sleep(0.5)
                    continue
                break

            last_failure = failure
            if failure.status == 429 and limiter is not None:
                cd = limiter.record_upstream_429(secret, failure.message)
                if cd > 0:
                    failure.retry_after = max(1, int(cd))
            cooldown = self._failover_cooldown(failure.status)
            if cooldown is not None:
                self._mark_key_failed(candidate, cooldown)
                if index + 1 < total:
                    route = trace.context["route"] if trace is not None else path
                    next_label = candidates[index + 1].get("label") or f"idx:{index + 1}"
                    self._log_event(f"FAILOVER {route} status={failure.status} next={next_label}")
                    continue
            break

        if last_failure is None and skipped_cd is not None:
            rem, reason = skipped_cd
            route = trace.context["route"] if trace is not None else path
            self._log_event(f"CIRCUIT_OPEN {route} remaining={rem}s")
            msg = (
                f"Upstream rate limited (retry in {rem}s): {reason}"
                if reason else f"Upstream rate limited (retry in {rem}s)"
            )
            last_failure = UpstreamFailure(429, "upstream_cooldown", msg, retry_after=rem)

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

    def _open_compacted(
        self,
        payload_obj: dict,
        raw_fallback: bytes | None,
        candidates: list[dict],
        trace: RequestTrace,
        *,
        already_sanitized: bool = False,
        chat_body: dict | None = None,
    ):
        """Sanitize tool pairs, run proactive compaction/pruning, and retry once on 400 turn limit."""
        sanitized_changed = False
        if not already_sanitized and isinstance(payload_obj.get("input"), list):
            cleaned_input, changed = sanitize_tool_pairs_checked(payload_obj["input"])
            if changed:
                payload_obj = dict(payload_obj)
                payload_obj["input"] = cleaned_input
                sanitized_changed = True

        if compaction.is_agent_payload(payload_obj):
            compacted, folded = compaction.compact_responses_body(
                payload_obj,
                max_items=self.config.max_input_items,
                mode=self.config.input_compact_mode,
                tool_max_chars=self.config.compact_tool_max_chars,
                compact_max_chars=self.config.compact_max_chars,
            )
            if folded > 0:
                trace.compacted += folded
                before = len(payload_obj.get("input", []))
                after = len(compacted.get("input", []))
                self._log_event(
                    f"COMPACT proactive {trace.context['route']} {before}->{after} folded={folded}"
                )
                if isinstance(compacted.get("input"), list):
                    cleaned_input, sanitized = sanitize_tool_pairs_checked(
                        compacted["input"]
                    )
                    if sanitized:
                        compacted = dict(compacted)
                        compacted["input"] = cleaned_input
                        sanitized_changed = True
            if (
                self.config.input_compact_mode != "off"
                and isinstance(compacted.get("input"), list)
            ):
                pruned_items, pruned_count, saved_chars = (
                    pruning.prune_old_tool_outputs(
                        compacted["input"],
                        protect_chars=self.config.prune_protect_chars,
                        min_reclaim_chars=self.config.prune_min_reclaim_chars,
                        trigger_chars=self.config.prune_trigger_chars,
                        bucket_size=pruning._DEFAULT_PRUNE_BUCKET,
                    )
                )
                if pruned_count > 0:
                    compacted = dict(compacted)
                    compacted["input"] = pruned_items
                    sanitized_changed = True
                    self._log_event(
                        f"PRUNE {trace.context['route']} pruned={pruned_count} saved_chars={saved_chars}"
                    )
        else:
            compacted, folded = payload_obj, 0

        if self.config.prompt_cache_key_enabled:
            existing_ck = compacted.get("prompt_cache_key")
            if not isinstance(existing_ck, str) or not existing_ck.strip():
                model_val = compacted.get("model")
                inst_val = compacted.get("instructions")
                compacted = dict(compacted)
                compacted["prompt_cache_key"] = derive_prompt_cache_key(
                    model_val if isinstance(model_val, str) else "",
                    inst_val if isinstance(inst_val, str) else "",
                    payload_obj.get("input"),
                )
                sanitized_changed = True
        elif "prompt_cache_key" in compacted:
            compacted = dict(compacted)
            compacted.pop("prompt_cache_key", None)
            sanitized_changed = True

        if folded > 0 or sanitized_changed or raw_fallback is None:
            upstream_body = json.dumps(
                compacted, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
        else:
            upstream_body = raw_fallback

        cache_key_val = compacted.get("prompt_cache_key")
        session_id = None
        if isinstance(cache_key_val, str) and cache_key_val.strip():
            ck = cache_key_val.strip()
            try:
                session_id = str(uuid.UUID(ck))
            except ValueError:
                session_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"session:{ck}"))
        self._last_upstream_body = upstream_body
        self._last_session_id = session_id
        self.capture_request_meta(trace, compacted, chat_body=chat_body, session_id=session_id)
        trace.started = time.monotonic()
        response, status, content_type, failure = self.open_with_failover(
            "POST", "/v1/responses", upstream_body, candidates, trace=trace, session_id=session_id
        )
        if (
            response is None
            and failure is not None
            and self.config.input_compact_mode != "off"
            and compaction.is_input_limit_error(failure.status, failure.code, failure.message)
            and isinstance(compacted.get("input"), list)
            and len(compacted["input"]) > 10
        ):
            half = max(10, len(compacted["input"]) // 2)
            tighter_limit = (
                min(self.config.max_input_items, half) if self.config.max_input_items > 0 else half
            )
            retried, folded2 = compaction.compact_responses_body(
                compacted,
                max_items=tighter_limit,
                mode=self.config.input_compact_mode,
                tool_max_chars=self.config.compact_tool_max_chars,
                compact_max_chars=self.config.compact_max_chars,
            )
            if folded2 > 0:
                trace.compacted += folded2
                before = len(compacted.get("input", []))
                after = len(retried.get("input", []))
                self._log_event(
                    f"COMPACT reactive {trace.context['route']} {before}->{after} folded={folded2}"
                )
                if isinstance(retried.get("input"), list):
                    cleaned_input, sanitized = sanitize_tool_pairs_checked(
                        retried["input"]
                    )
                    if sanitized:
                        retried = dict(retried)
                        retried["input"] = cleaned_input
                retry_body = json.dumps(retried, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                self._last_upstream_body = retry_body
                response, status, content_type, failure = self.open_with_failover(
                    "POST", "/v1/responses", retry_body, candidates, trace=trace, session_id=session_id
                )
        return response, status, content_type, failure

    def _read_and_resolve(
        self,
        trace: RequestTrace,
        api_key: str | None,
        candidates: list[dict] | None,
    ) -> tuple[bytes, dict, list[dict]] | None:
        try:
            raw_body = self.read_request_body()
        except RequestBodyTooLarge:
            self.send_payload_too_large()
            self.dump_response(trace)
            return None

        parsed, valid = self.parse_json_body(raw_body)
        if not valid or parsed is None:
            self.send_invalid_json()
            self.dump_response(trace)
            return None

        model = parsed.get("model")
        trace.model = model if isinstance(model, str) else ""
        self.dump_inbound(trace, raw_body)

        resolved = self._resolve_candidates(api_key, candidates)
        if resolved is None:
            self.dump_response(trace)
            return None
        return raw_body, parsed, resolved

    def _send_open_failure(self, trace: RequestTrace, failure) -> None:
        if failure is not None:
            self.capture_error(trace, failure.message, failure.code)
            self.dump_response(trace, status=failure.status)
            self.send_failure(failure)
        else:
            self.capture_error(trace, "Upstream unreachable", "upstream_unreachable")
            self.dump_response(trace, status=502)
            self.send_network_error()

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
        req = self._read_and_resolve(trace, api_key, candidates)
        if req is None:
            return
        raw_body, parsed, resolved = req

        response, status, content_type, failure = self._open_compacted(
            parsed, raw_body, resolved, trace
        )
        if response is None:
            self._send_open_failure(trace, failure)
            return

        try:
            if "text/event-stream" in content_type.lower():
                trace.stream = True
                self.stream_passthrough_responses(response, trace)
                return
            body = response.read()
        except _READ_ERRORS:
            response.close()
            self.capture_error(trace, "Upstream unreachable", "upstream_unreachable")
            self.dump_response(trace, status=502)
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
            usage_obj = upstream_json.get("usage")
            trace.prompt_tokens, trace.completion_tokens = _tokens(
                usage_obj, "input_tokens", "output_tokens"
            )
            trace.cached_tokens = _cached_tokens(usage_obj)

        value, truncated = self.dump_body(trace, body)
        self.dump_response(trace, body=value, truncated=truncated)
        self.send_raw(status, content_type, sanitize_json_body(body, content_type))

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
        req = self._read_and_resolve(trace, api_key, candidates)
        if req is None:
            return
        _, body, resolved = req

        try:
            responses_body = translate_chat_request(body)
        except ValueError as exc:
            self.capture_error(trace, str(exc), "invalid_request")
            self.send_error_body(
                400, "invalid_request_error", "invalid_request", str(exc)
            )
            return
        response, _, _, failure = self._open_compacted(
            responses_body, None, resolved, trace, already_sanitized=True, chat_body=body
        )
        if response is None:
            self._send_open_failure(trace, failure)
            return

        if responses_body.get("stream") is True:
            trace.stream = True
            retry_body = getattr(self, "_last_upstream_body", None)
            retry_sid = getattr(self, "_last_session_id", None)
            reopen = None
            if retry_body is not None:
                reopen = lambda: self.open_with_failover(
                    "POST", "/v1/responses", retry_body, resolved, trace=trace, session_id=retry_sid
                )
            self.stream_chat_response(response, body, trace, reopen_upstream=reopen)
            return

        try:
            upstream_json_bytes = response.read()
        except _READ_ERRORS:
            self.capture_error(trace, "Upstream unreachable", "upstream_unreachable")
            self.dump_response(trace, status=502)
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
        chat_payload = translate_responses_to_chat(upstream_json, body.get("model") or DEFAULT_MODEL)
        chat_usage = chat_payload.get("usage")
        trace.prompt_tokens, trace.completion_tokens = _tokens(chat_usage, "prompt_tokens", "completion_tokens")
        trace.cached_tokens = _cached_tokens(chat_usage)
        value, truncated = self.dump_body(trace, upstream_json_bytes)
        self.dump_response(trace, body=value, truncated=truncated)
        self.send_json(200, chat_payload)
