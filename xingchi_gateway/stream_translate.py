"""Pure state and helpers for mapping Responses SSE events -> Chat chunks.

Separated from translate.py to keep module sizes compact and avoid circular
imports. Performs no I/O, reads no env vars, and opens no sockets.
"""

from __future__ import annotations

from .stream_tools import _StreamToolsMixin, json_string


def chat_usage_from_responses(usage) -> dict:
    if not isinstance(usage, dict):
        usage = {}
    prompt_tokens = usage.get("input_tokens", 0)
    completion_tokens = usage.get("output_tokens", 0)
    total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)
    result: dict = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }
    in_details = usage.get("input_tokens_details")
    if isinstance(in_details, dict):
        cached = in_details.get("cached_tokens")
        if isinstance(cached, int) and not isinstance(cached, bool):
            result["prompt_tokens_details"] = {"cached_tokens": cached}
    out_details = usage.get("output_tokens_details")
    if isinstance(out_details, dict):
        reasoning = out_details.get("reasoning_tokens")
        if isinstance(reasoning, int) and not isinstance(reasoning, bool):
            result["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    return result


def response_created_value(value) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return 0
    return 0


_READINESS_EVENTS = frozenset(
    {
        "response.created",
        "response.in_progress",
        "response.reasoning_summary_part.added",
        "response.reasoning_summary_part.done",
        "response.reasoning_summary_text.delta",
        "response.reasoning_text.delta",
    }
)

_MAX_PENDING_WS_CHARS = 256


class ChatStreamState(_StreamToolsMixin):
    """Pure state machine mapping Responses SSE events into Chat chunks."""

    def __init__(self, fallback_model: str):
        self.upstream_id = ""
        self.created = 0
        self.model = fallback_model
        self.usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        self.first_chunk = True
        self.function_called = False
        self.text_chars = 0
        self.non_ws_text_chars = 0
        self.refusal_chars = 0
        self.tool_index_by_item: dict[str, int] = {}
        self.tool_index_by_output: dict[int, int] = {}
        self._tool_args_chunks: dict[int, list[str]] = {}
        self._tool_args_lens: dict[int, int] = {}
        self._text_chunks: dict[tuple[int, int], list[str]] = {}
        self._text_lens: dict[tuple[int, int], int] = {}
        self._refusal_chunks: dict[tuple[int, int], list[str]] = {}
        self._refusal_lens: dict[tuple[int, int], int] = {}
        self._unkeyed_text_chunks: list[str] = []
        self._unkeyed_text_len = 0
        self._unkeyed_refusal_chunks: list[str] = []
        self._unkeyed_refusal_len = 0
        self._pending_ws: list[str] = []
        self._pending_ws_len = 0
        self._emitted_ws = False
        self.next_tool_index = 0

    def has_useful_output(self) -> bool:
        return (
            self.function_called
            or self.text_chars > 0
            or self.refusal_chars > 0
            or self._pending_ws_len > 0
        )

    def has_visible_output(self) -> bool:
        return (
            self.function_called
            or self.non_ws_text_chars > 0
            or self.refusal_chars > 0
            or self._emitted_ws
        )

    def reset_for_retry(self) -> None:
        """Reset stream state for an in-stream retry without repeating the role chunk."""
        self.upstream_id = ""
        self.created = 0
        self.usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        self.function_called = False
        self.text_chars = 0
        self.non_ws_text_chars = 0
        self.refusal_chars = 0
        self.tool_index_by_item.clear()
        self.tool_index_by_output.clear()
        self._tool_args_chunks.clear()
        self._tool_args_lens.clear()
        self._text_chunks.clear()
        self._text_lens.clear()
        self._refusal_chunks.clear()
        self._refusal_lens.clear()
        self._unkeyed_text_chunks.clear()
        self._unkeyed_text_len = 0
        self._unkeyed_refusal_chunks.clear()
        self._unkeyed_refusal_len = 0
        self._pending_ws = []
        self._pending_ws_len = 0
        self._emitted_ws = False
        self.next_tool_index = 0

    def update_metadata(self, data: dict) -> None:
        nested = data.get("response")
        if not isinstance(nested, dict):
            nested = data
        upstream_id = nested.get("id")
        if isinstance(upstream_id, str) and upstream_id:
            self.upstream_id = upstream_id
        created = nested.get("created_at", nested.get("created", self.created))
        self.created = response_created_value(created)
        model = nested.get("model")
        if isinstance(model, str) and model:
            self.model = model
        usage = nested.get("usage")
        if isinstance(usage, dict):
            self.usage = chat_usage_from_responses(usage)

    def build_chunk(self, delta: dict, finish_reason=None) -> dict:
        return {
            "id": self.upstream_id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason,
                }
            ],
        }

    def _delta(self) -> dict:
        delta: dict = {}
        if self.first_chunk:
            delta["role"] = "assistant"
            self.first_chunk = False
        return delta

    def _finish_reason(self, data: dict) -> str:
        nested = data.get("response")
        if not isinstance(nested, dict):
            nested = data
        if self.function_called:
            return "tool_calls"
        status = nested.get("status")
        if status == "failed":
            return "error"
        incomplete = nested.get("incomplete_details")
        if isinstance(incomplete, dict):
            reason = incomplete.get("reason")
            if reason == "content_filter":
                return "content_filter"
            if reason == "max_output_tokens":
                return "length"
        if status == "incomplete":
            return "length"
        return "stop"

    def _completed_chunk(self, finish_reason: str, error_info: dict | None = None) -> dict:
        chunk = self.build_chunk({}, finish_reason)
        chunk["usage"] = self.usage
        if error_info is not None:
            chunk["error"] = error_info
        return chunk

    @staticmethod
    def _extract_failed_error(event: dict) -> dict:
        nested = event.get("response")
        if not isinstance(nested, dict):
            nested = event
        err = nested.get("error") or event.get("error")
        message = ""
        code = None
        if isinstance(err, dict):
            if isinstance(err.get("message"), str):
                message = err["message"][:500]
            if isinstance(err.get("code"), str):
                code = err["code"]
        elif isinstance(err, str):
            message = err[:500]
        if not message:
            message = "Upstream response failed"
        result: dict = {"message": message, "type": "upstream_error"}
        if code:
            result["code"] = code
        return result

    def _ensure_started(self) -> list[dict]:
        if not self.first_chunk:
            return []
        delta = self._delta()
        delta["content"] = ""
        return [self.build_chunk(delta)]

    @staticmethod
    def _content_key(
        event: dict, output_index_override: int | None = None
    ) -> tuple[int, int] | None:
        out_idx = (
            output_index_override
            if output_index_override is not None
            else event.get("output_index")
        )
        if not isinstance(out_idx, int) or isinstance(out_idx, bool):
            return None
        content_idx = event.get("content_index", 0)
        if not isinstance(content_idx, int) or isinstance(content_idx, bool):
            content_idx = 0
        return (out_idx, content_idx)

    def take_pending_ws(self) -> str:
        """Return buffered leading whitespace and clear it."""
        pending = "".join(self._pending_ws)
        self._pending_ws = []
        self._pending_ws_len = 0
        return pending

    def flush_pending_ws(self) -> list[dict]:
        """Emit buffered leading whitespace as a final content chunk."""
        pending = self.take_pending_ws()
        if not pending:
            return []
        self.text_chars += len(pending)
        self._unkeyed_text_chunks.append(pending)
        self._unkeyed_text_len += len(pending)
        delta = self._delta()
        delta["content"] = pending
        return [self.build_chunk(delta)]

    def _emit_text(
        self,
        key: tuple[int, int] | None,
        text: str,
        is_refusal: bool = False,
    ) -> list[dict]:
        if not text:
            return []
        if not is_refusal:
            if not self.has_visible_output() and text.isspace():
                self._pending_ws.append(text)
                self._pending_ws_len += len(text)
                if self._pending_ws_len > _MAX_PENDING_WS_CHARS:
                    text = self.take_pending_ws()
                    self._emitted_ws = True
                else:
                    return []
            elif self._pending_ws_len:
                text = self.take_pending_ws() + text
        tlen = len(text)
        if is_refusal:
            self.refusal_chars += tlen
            if key is not None:
                self._refusal_chunks.setdefault(key, []).append(text)
                self._refusal_lens[key] = self._refusal_lens.get(key, 0) + tlen
            else:
                self._unkeyed_refusal_chunks.append(text)
                self._unkeyed_refusal_len += tlen
        else:
            self.text_chars += tlen
            self.non_ws_text_chars += sum(1 for ch in text if not ch.isspace())
            if key is not None:
                self._text_chunks.setdefault(key, []).append(text)
                self._text_lens[key] = self._text_lens.get(key, 0) + tlen
            else:
                self._unkeyed_text_chunks.append(text)
                self._unkeyed_text_len += tlen
        delta = self._delta()
        delta["refusal" if is_refusal else "content"] = text
        return [self.build_chunk(delta)]

    def _reconcile_done_text(
        self,
        key: tuple[int, int] | None,
        full_text: object,
        is_refusal: bool = False,
    ) -> list[dict]:
        if not isinstance(full_text, str) or not full_text:
            return []
        if not is_refusal and self._pending_ws_len:
            pending = self.take_pending_ws()
            if not full_text.startswith(pending):
                full_text = pending + full_text
        chunks_store = self._refusal_chunks if is_refusal else self._text_chunks
        lens_store = self._refusal_lens if is_refusal else self._text_lens
        unkeyed_chunks = (
            self._unkeyed_refusal_chunks if is_refusal else self._unkeyed_text_chunks
        )
        unkeyed_len = (
            self._unkeyed_refusal_len if is_refusal else self._unkeyed_text_len
        )

        emitted_len = lens_store.get(key, 0) if key is not None else 0
        if emitted_len == 0 and unkeyed_len > 0 and not chunks_store:
            emitted_len = unkeyed_len
            if key is not None:
                chunks_store[key] = list(unkeyed_chunks)
                lens_store[key] = unkeyed_len
                if is_refusal:
                    self._unkeyed_refusal_chunks.clear()
                    self._unkeyed_refusal_len = 0
                else:
                    self._unkeyed_text_chunks.clear()
                    self._unkeyed_text_len = 0
            else:
                if len(full_text) <= emitted_len:
                    return []
                emitted = "".join(unkeyed_chunks)
                if full_text.startswith(emitted):
                    return self._emit_text(
                        key, full_text[emitted_len:], is_refusal=is_refusal
                    )
                return []

        if emitted_len == 0:
            return self._emit_text(key, full_text, is_refusal=is_refusal)
        if len(full_text) <= emitted_len:
            return []
        chunks = chunks_store.get(key, [])
        emitted = "".join(chunks)
        chunks[:] = [emitted]
        if full_text.startswith(emitted):
            return self._emit_text(
                key, full_text[emitted_len:], is_refusal=is_refusal
            )
        return []

    def _output_text_chunk(self, event: dict) -> list[dict]:
        text = event.get("delta")
        if not isinstance(text, str):
            return []
        return self._emit_text(self._content_key(event), text, is_refusal=False)

    def _output_text_done(self, event: dict) -> list[dict]:
        return self._reconcile_done_text(
            self._content_key(event), event.get("text"), is_refusal=False
        )

    def _refusal_chunk(self, event: dict) -> list[dict]:
        text = event.get("delta")
        if not isinstance(text, str):
            return []
        return self._emit_text(self._content_key(event), text, is_refusal=True)

    def _refusal_done(self, event: dict) -> list[dict]:
        return self._reconcile_done_text(
            self._content_key(event), event.get("refusal"), is_refusal=True
        )

    def _reconcile_message_item(
        self, item: dict, output_index: int | None
    ) -> list[dict]:
        content = item.get("content")
        if not isinstance(content, list):
            return []
        chunks: list[dict] = []
        for c_idx, part in enumerate(content):
            if not isinstance(part, dict):
                continue
            key = (
                (output_index, c_idx)
                if isinstance(output_index, int) and not isinstance(output_index, bool)
                else None
            )
            part_type = part.get("type")
            if part_type == "output_text":
                chunks.extend(
                    self._reconcile_done_text(key, part.get("text"), is_refusal=False)
                )
            elif part_type == "refusal":
                chunks.extend(
                    self._reconcile_done_text(key, part.get("refusal"), is_refusal=True)
                )
        return chunks

    def _reconcile_completed_output(self, event: dict) -> list[dict]:
        nested = event.get("response")
        if not isinstance(nested, dict):
            nested = event
        output = nested.get("output")
        chunks: list[dict] = []
        if isinstance(output, list):
            for idx, item in enumerate(output):
                if not isinstance(item, dict):
                    continue
                item_type = item.get("type")
                if item_type == "message":
                    chunks.extend(self._reconcile_message_item(item, idx))
                elif item_type == "function_call":
                    tool_index, added = self._announce_tool(item, idx)
                    chunks.extend(added)
                    chunks.extend(
                        self._reconcile_done_args(
                            tool_index,
                            item.get("arguments"),
                            ensure_non_empty=True,
                        )
                    )
        chunks.extend(self.finalize_empty_tool_args())
        return chunks

    def translate_event(self, event_name: str, event: dict) -> list[dict]:
        """Map one SSE event and return zero or more Chat completion chunks."""
        event_type = event_name or event.get("type", "")
        self.update_metadata(event)
        if event_type in _READINESS_EVENTS:
            return self._ensure_started()
        if event_type == "response.output_text.delta":
            return self._output_text_chunk(event)
        if event_type == "response.output_text.done":
            return self._output_text_done(event)
        if event_type == "response.refusal.delta":
            return self._refusal_chunk(event)
        if event_type == "response.refusal.done":
            return self._refusal_done(event)
        if event_type == "response.output_item.added":
            return self._output_item_added(event)
        if event_type == "response.function_call_arguments.delta":
            return self._arguments_delta(event)
        if event_type == "response.function_call_arguments.done":
            return self._arguments_done(event)
        if event_type == "response.output_item.done":
            return self._output_item_done(event)
        if event_type in ("response.completed", "response.incomplete"):
            self.update_metadata(event)
            chunks = self._reconcile_completed_output(event)
            chunks.extend(self.flush_pending_ws())
            chunks.append(self._completed_chunk(self._finish_reason(event)))
            return chunks
        if event_type == "response.failed":
            self.update_metadata(event)
            return [self._completed_chunk("error", self._extract_failed_error(event))]
        if event_type == "error":
            self.update_metadata(event)
            nested = event.get("error")
            source = {"error": nested} if isinstance(nested, dict) else {"error": event}
            return [self._completed_chunk("error", self._extract_failed_error(source))]
        return []


def stream_closed_chunk(state: ChatStreamState) -> dict:
    """Final chunk when upstream closes the stream without response.completed."""
    delta: dict = {}
    if state.first_chunk:
        delta["role"] = "assistant"
    finish = "tool_calls" if state.function_called else "stop"
    chunk = state.build_chunk(delta, finish)
    chunk["usage"] = state.usage
    return chunk


def stream_done_chunk(state: ChatStreamState) -> dict:
    """Final chunk when upstream sends [DONE] without response.completed."""
    finish = "tool_calls" if state.function_called else "stop"
    pending = state.take_pending_ws()
    delta: dict = {}
    if pending:
        state.text_chars += len(pending)
        state._unkeyed_text_chunks.append(pending)
        state._unkeyed_text_len += len(pending)
        delta["content"] = pending
        if state.first_chunk:
            delta["role"] = "assistant"
    chunk = state.build_chunk(delta, finish)
    chunk["usage"] = state.usage
    return chunk


__all__ = [
    "ChatStreamState",
    "chat_usage_from_responses",
    "json_string",
    "response_created_value",
    "stream_closed_chunk",
    "stream_done_chunk",
]
