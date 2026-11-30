"""Mixin streaming SSE untuk ProxyMixin.

Mengalirkan passthrough SSE Responses dan menerjemahkan event SSE Responses
menjadi chunk Chat Completions sambil mencatat usage dan diagnostic log.
"""

from __future__ import annotations

import json

from .config import DEFAULT_MODEL
from .handler_io import close_quietly
from .trace import RequestTrace
from .translate import (
    ChatStreamState,
    stream_closed_chunk,
    stream_done_chunk,
    strip_instructions,
)
from .upstream import read_stream_response


class StreamMixin:
    """Potongan proxy yang menangani streaming SSE ke client."""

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
                            strip_instructions(parsed),
                            ensure_ascii=False,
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
                        for extra in state.finalize_empty_tool_args():
                            if not self.write_sse_json(extra):
                                disconnected = True
                                break
                        if disconnected:
                            break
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
        for extra in state.finalize_empty_tool_args():
            if not self.write_sse_json(extra):
                return
        if not self.write_sse_json(stream_closed_chunk(state)):
            return
        self.write_done()
