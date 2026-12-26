"""SSE streaming mixin for ProxyMixin.

Streams Responses SSE passthrough and translates Responses SSE events into
Chat Completions chunks with usage tracking, keepalive, and diagnostic logs.
"""

from __future__ import annotations

import json
import threading
import time

from .config import DEFAULT_MODEL, DEFAULT_SSE_KEEPALIVE_SECONDS
from .handler_io import close_quietly
from .trace import RequestTrace, sanitize_error_message
from .translate import (
    ChatStreamState,
    stream_done_chunk,
    strip_instructions,
)
from .upstream import UpstreamStreamError, read_stream_response

_PERMANENT_STREAM_ERRORS = (
    "invalid_request",
    "invalid_api_key",
    "authentication",
    "unauthorized",
    "permission",
    "forbidden",
    "content_filter",
    "context_length_exceeded",
    "insufficient_quota",
    "model_not_found",
    "bad_request",
)


def _is_retryable_stream_failure(err_code: object, err_msg: str) -> bool:
    haystack = f"{err_code or ''} {err_msg or ''}".lower()
    return not any(token in haystack for token in _PERMANENT_STREAM_ERRORS)


def _extract_stream_error(parsed: dict) -> tuple[str, object]:
    nested = parsed.get("response")
    if not isinstance(nested, dict):
        nested = parsed
    err = nested.get("error")
    if not isinstance(err, dict):
        err = parsed.get("error") if isinstance(parsed.get("error"), dict) else parsed
    message = err.get("message") if isinstance(err.get("message"), str) else ""
    code = err.get("code") if isinstance(err.get("code"), str) else None
    return message or "Upstream stream error", code


class _SseKeepalive:
    """Periodically sends ': keepalive' SSE comments while upstream is silent."""

    def __init__(self, handler, interval: float):
        self._handler = handler
        self._interval = interval
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._last_write = time.monotonic()
        self._dead = False
        self._thread: threading.Thread | None = None

    def start(self) -> "_SseKeepalive":
        if self._interval > 0:
            self._thread = threading.Thread(
                target=self._loop, name="sse-keepalive", daemon=True
            )
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)

    def write_bytes(self, payload: bytes, flush: bool = True) -> bool:
        with self._lock:
            if self._dead:
                return False
            if not self._handler.write_bytes(payload):
                self._dead = True
                return False
            if flush and not self._handler.flush_client():
                self._dead = True
                return False
            self._last_write = time.monotonic()
            return True

    def write_json(self, payload: dict) -> bool:
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return self.write_bytes(f"data: {data}\n\n".encode("utf-8"))

    def write_done(self) -> bool:
        return self.write_bytes(b"data: [DONE]\n\n")

    def _loop(self) -> None:
        if self._interval <= 0:
            return
        while not self._dead and not self._stop.is_set():
            remaining = self._interval - (time.monotonic() - self._last_write)
            if remaining > 0:
                if self._stop.wait(remaining):
                    return
                continue
            with self._lock:
                if self._dead or self._stop.is_set():
                    return
                if time.monotonic() - self._last_write < self._interval:
                    continue
                if not self._handler.write_bytes(b": keepalive\n\n"):
                    self._dead = True
                    return
                if not self._handler.flush_client():
                    self._dead = True
                    return
                self._last_write = time.monotonic()


class StreamMixin:
    """Proxy mixin handling SSE streaming back to clients."""

    def _keepalive_interval(self) -> float:
        config = getattr(self, "config", None)
        value = getattr(
            config, "sse_keepalive_seconds", DEFAULT_SSE_KEEPALIVE_SECONDS
        )
        return float(value) if isinstance(value, (int, float)) and value > 0 else 0.0

    def stream_passthrough_responses(
        self, response, trace: RequestTrace | None = None
    ) -> None:
        content_type = response.headers.get("Content-Type", "text/event-stream")
        self.start_sse(response.status, content_type)
        route = trace.context["route"] if trace is not None else self.request_path()
        keepalive = _SseKeepalive(self, self._keepalive_interval()).start()
        disconnected = False
        saw_done = False
        saw_terminal_event = False
        stream_error: UpstreamStreamError | None = None
        terminal_events = ("response.completed", "response.incomplete", "response.failed", "error")

        try:
            try:
                for event_name, data in read_stream_response(response):
                    if not data:
                        continue
                    if trace is not None:
                        self.accumulate_sse(trace, data)
                    if data == "[DONE]":
                        saw_done = True
                    else:
                        event_type = event_name
                        has_instructions = '"instructions"' in data
                        has_unicode_escape = "\\u" in data
                        need_usage = trace is not None and '"usage"' in data
                        looks_error = event_type == "error" or '"error"' in data
                        looks_terminal = event_type in terminal_events or any(
                            marker in data for marker in terminal_events
                        )
                        if (
                            has_instructions
                            or has_unicode_escape
                            or need_usage
                            or looks_error
                            or looks_terminal
                            or event_type == "error"
                        ):
                            try:
                                parsed = json.loads(data)
                            except json.JSONDecodeError:
                                parsed = None
                            except RecursionError:
                                raise UpstreamStreamError(
                                    "invalid_event", "Upstream SSE JSON exceeded nesting limit"
                                )
                            if isinstance(parsed, dict):
                                if not event_type:
                                    nested_type = parsed.get("type")
                                    if isinstance(nested_type, str):
                                        event_type = nested_type
                                if need_usage:
                                    self.capture_stream_usage(trace, parsed)
                                if has_instructions or has_unicode_escape:
                                    try:
                                        data = json.dumps(
                                            strip_instructions(parsed),
                                            ensure_ascii=False,
                                            separators=(",", ":"),
                                        )
                                    except RecursionError:
                                        raise UpstreamStreamError(
                                            "invalid_event",
                                            "Upstream SSE JSON exceeded nesting limit",
                                        )
                                if event_type in terminal_events:
                                    saw_terminal_event = True
                                if event_type in ("response.failed", "error") and trace is not None:
                                    message, code = _extract_stream_error(parsed)
                                    self.capture_error(trace, message, code)
                    lines = []
                    if event_name:
                        lines.append(f"event: {event_name}")
                    for piece in data.split("\n"):
                        lines.append(f"data: {piece}")
                    frame = ("\n".join(lines) + "\n\n").encode("utf-8")
                    if not keepalive.write_bytes(frame):
                        disconnected = True
                        break
            except UpstreamStreamError as exc:
                stream_error = exc
        finally:
            keepalive.stop()
            close_quietly(response)
            if trace is not None:
                self.dump_response(trace, stream=True)

        if disconnected:
            if not saw_done and not saw_terminal_event:
                self.capture_error(trace, "client_disconnected")
            self._log_event(f"STREAM_INCOMPLETE {route} reason=client_disconnected")
        elif stream_error is not None:
            self.capture_error(
                trace, stream_error.detail or stream_error.reason, stream_error.reason
            )
            self._log_event(
                f"STREAM_INCOMPLETE {route} reason={stream_error.reason} "
                f"detail={stream_error.detail}"
            )
        elif not saw_done and not saw_terminal_event:
            self.capture_error(trace, "upstream_eof")
            self._log_event(f"STREAM_INCOMPLETE {route} reason=upstream_eof")

    def stream_chat_response(
        self,
        response,
        chat_request: dict,
        trace: RequestTrace | None = None,
        reopen_upstream=None,
        retry_delay: float = 1.0,
    ) -> None:
        state = ChatStreamState(chat_request.get("model") or DEFAULT_MODEL)
        self.start_sse()
        keepalive = _SseKeepalive(self, self._keepalive_interval()).start()
        sent_completed = False
        saw_done = False
        disconnected = False
        stream_error: UpstreamStreamError | None = None
        route = trace.context["route"] if trace is not None else self.request_path()
        current_response = response

        try:
            for stream_attempt in range(2):
                retried_in_stream = False
                stream_error = None
                try:
                    for event_name, data in read_stream_response(current_response):
                        if not data:
                            continue
                        if trace is not None:
                            self.accumulate_sse(trace, data)
                        if data == "[DONE]":
                            saw_done = True
                            if not sent_completed:
                                self._log_event(
                                    f"STREAM_INCOMPLETE {route} reason=done_without_completed "
                                    f"text_chars={state.text_chars} tools={state.next_tool_index}"
                                )
                                if not state.has_useful_output():
                                    break
                                for extra in state.finalize_empty_tool_args():
                                    if not keepalive.write_json(extra):
                                        disconnected = True
                                        break
                                if disconnected:
                                    break
                                if not keepalive.write_json(stream_done_chunk(state)):
                                    disconnected = True
                                    break
                                sent_completed = True
                            if not keepalive.write_done():
                                disconnected = True
                            break

                        try:
                            event = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        except RecursionError:
                            raise UpstreamStreamError(
                                "invalid_event", "Upstream SSE JSON exceeded nesting limit"
                            )
                        if not isinstance(event, dict):
                            continue

                        chunks = state.translate_event(event_name, event)
                        event_type = event_name or event.get("type")
                        if (
                            event_type == "response.failed"
                            and stream_attempt == 0
                            and reopen_upstream is not None
                            and not state.has_visible_output()
                        ):
                            err_obj = (
                                chunks[-1].get("error")
                                if chunks and isinstance(chunks[-1].get("error"), dict)
                                else {}
                            )
                            err_msg = err_obj.get("message", "")
                            err_code = err_obj.get("code")
                            if _is_retryable_stream_failure(err_code, err_msg):
                                self._log_event(
                                    f"STREAM_RETRY {route} reason=response.failed "
                                    f"text_chars={state.text_chars} "
                                    f"error={sanitize_error_message(str(err_msg), err_code)!r}"
                                )
                                close_quietly(current_response)
                                current_response = None
                                if retry_delay > 0:
                                    time.sleep(retry_delay)
                                new_resp, _, _, _ = reopen_upstream()
                                if new_resp is not None:
                                    current_response = new_resp
                                    state.reset_for_retry()
                                    retried_in_stream = True
                                    break

                        for chunk in chunks:
                            if not keepalive.write_json(chunk):
                                disconnected = True
                                break
                        if disconnected:
                            break
                        if event_type in (
                            "response.completed",
                            "response.incomplete",
                            "response.failed",
                            "error",
                        ):
                            finish_reason = (
                                chunks[-1]["choices"][0]["finish_reason"]
                                if chunks
                                else "unknown"
                            )
                            err_msg = (
                                chunks[-1].get("error", {}).get("message", "")
                                if chunks and isinstance(chunks[-1].get("error"), dict)
                                else ""
                            )
                            if (
                                event_type != "response.completed"
                                or finish_reason in ("length", "error", "content_filter")
                                or not state.has_useful_output()
                            ):
                                detail_suffix = (
                                    f" error={sanitize_error_message(str(err_msg))!r}"
                                    if err_msg
                                    else ""
                                )
                                self._log_event(
                                    f"STREAM_FINISH {route} event={event_type} "
                                    f"finish={finish_reason} text_chars={state.text_chars} "
                                    f"tools={state.next_tool_index}{detail_suffix}"
                                )
                            sent_completed = True
                            if trace is not None:
                                if event_type in ("response.failed", "error"):
                                    err_code = (
                                        chunks[-1].get("error", {}).get("code")
                                        if chunks and isinstance(chunks[-1].get("error"), dict)
                                        else None
                                    )
                                    self.capture_error(trace, err_msg or event_type, err_code)
                                else:
                                    self.capture_stream_usage(trace, event)
                            if not keepalive.write_done():
                                disconnected = True
                            break
                except UpstreamStreamError as exc:
                    stream_error = exc
                if not retried_in_stream:
                    break
        finally:
            keepalive.stop()
            if current_response is not None:
                close_quietly(current_response)
            if trace is not None:
                self.dump_response(trace, stream=True)

        if disconnected and not sent_completed:
            self.capture_error(trace, "client_disconnected")
            self._log_event(
                f"STREAM_INCOMPLETE {route} reason=client_disconnected "
                f"text_chars={state.text_chars} tools={state.next_tool_index}"
            )
            return
        if disconnected or sent_completed or saw_done:
            return
        if stream_error is not None:
            self.capture_error(trace, stream_error.detail or stream_error.reason, stream_error.reason)
            self._log_event(
                f"STREAM_INCOMPLETE {route} reason={stream_error.reason} "
                f"detail={stream_error.detail} text_chars={state.text_chars} "
                f"tools={state.next_tool_index}"
            )
            return
        self.capture_error(trace, "upstream_eof")
        self._log_event(
            f"STREAM_INCOMPLETE {route} reason=upstream_eof "
            f"text_chars={state.text_chars} tools={state.next_tool_index}"
        )
