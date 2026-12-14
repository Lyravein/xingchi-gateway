"""Tool-call streaming state mixin for Responses -> Chat SSE translation.

Pure state helpers separated from stream_translate.py to keep modules compact
and free of circular imports. Performs no I/O, reads no env vars, opens no sockets.
"""

from __future__ import annotations

import json


def json_string(value) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return str(value)


class _StreamToolsMixin:
    """Mixin handling tool-call registration, argument deltas, and reconciliation."""

    def _find_registered_tool(self, item: dict, output_index) -> int | None:
        item_id = item.get("id")
        if isinstance(item_id, str) and item_id in self.tool_index_by_item:
            return self.tool_index_by_item[item_id]
        call_id = item.get("call_id")
        if isinstance(call_id, str) and call_id in self.tool_index_by_item:
            return self.tool_index_by_item[call_id]
        if (
            isinstance(output_index, int)
            and not isinstance(output_index, bool)
            and output_index in self.tool_index_by_output
        ):
            return self.tool_index_by_output[output_index]
        return None

    def _announce_tool(self, item: dict, output_index=None) -> tuple[int, list[dict]]:
        existing = self._find_registered_tool(item, output_index)
        if existing is not None:
            return existing, []

        self.function_called = True
        tool_index = self.next_tool_index
        self.next_tool_index += 1

        raw_call_id = item.get("call_id") or item.get("id")
        call_id = (
            raw_call_id
            if isinstance(raw_call_id, str) and raw_call_id
            else f"call_{tool_index}"
        )
        item_id = item.get("id")
        if isinstance(item_id, str) and item_id:
            self.tool_index_by_item[item_id] = tool_index
        self.tool_index_by_item[call_id] = tool_index
        if isinstance(output_index, int) and not isinstance(output_index, bool):
            self.tool_index_by_output[output_index] = tool_index

        raw_args = item.get("arguments")
        if isinstance(raw_args, str):
            initial_args = raw_args
        elif raw_args is not None:
            initial_args = json_string(raw_args)
        else:
            initial_args = ""
        self._tool_args_chunks[tool_index] = [initial_args] if initial_args else []
        self._tool_args_lens[tool_index] = len(initial_args)

        name = item.get("name")
        delta = self._delta()
        delta["tool_calls"] = [
            {
                "index": tool_index,
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name if isinstance(name, str) else "",
                    "arguments": initial_args,
                },
            }
        ]
        return tool_index, [self.build_chunk(delta)]

    def _resolve_tool_index(self, event: dict) -> int | None:
        item_id = event.get("item_id")
        if isinstance(item_id, str) and item_id in self.tool_index_by_item:
            return self.tool_index_by_item[item_id]
        call_id = event.get("call_id")
        if isinstance(call_id, str) and call_id in self.tool_index_by_item:
            return self.tool_index_by_item[call_id]
        output_index = event.get("output_index")
        if (
            isinstance(output_index, int)
            and not isinstance(output_index, bool)
            and output_index in self.tool_index_by_output
        ):
            return self.tool_index_by_output[output_index]
        if self.next_tool_index > 0:
            return self.next_tool_index - 1
        return None

    def _emit_args_delta(self, tool_index: int, text: str) -> list[dict]:
        if not text:
            return []
        self._tool_args_chunks.setdefault(tool_index, []).append(text)
        self._tool_args_lens[tool_index] = self._tool_args_lens.get(tool_index, 0) + len(text)
        delta = self._delta()
        delta["tool_calls"] = [
            {
                "index": tool_index,
                "function": {"arguments": text},
            }
        ]
        return [self.build_chunk(delta)]

    def _reconcile_done_args(
        self, tool_index: int, raw_args: object, ensure_non_empty: bool = False
    ) -> list[dict]:
        if isinstance(raw_args, str):
            done_str = raw_args
        elif raw_args is not None:
            done_str = json_string(raw_args)
        else:
            done_str = ""

        emitted_len = self._tool_args_lens.get(tool_index, 0)
        if emitted_len == 0:
            text = done_str if done_str else ("{}" if ensure_non_empty else "")
            return self._emit_args_delta(tool_index, text)
        if not done_str or len(done_str) <= emitted_len:
            return []
        chunks = self._tool_args_chunks.get(tool_index, [])
        emitted = "".join(chunks)
        chunks[:] = [emitted]
        if done_str.startswith(emitted):
            return self._emit_args_delta(tool_index, done_str[emitted_len:])
        return []

    def finalize_empty_tool_args(self) -> list[dict]:
        chunks: list[dict] = []
        for idx in range(self.next_tool_index):
            if self._tool_args_lens.get(idx, 0) == 0:
                chunks.extend(self._emit_args_delta(idx, "{}"))
        return chunks

    def _output_item_added(self, event: dict) -> list[dict]:
        item = event.get("item")
        if not isinstance(item, dict):
            return []
        item_type = item.get("type")
        if item_type == "function_call":
            _, chunks = self._announce_tool(item, event.get("output_index"))
            return chunks
        if item_type in ("reasoning", "message"):
            return self._ensure_started()
        return []

    def _output_item_done(self, event: dict) -> list[dict]:
        item = event.get("item")
        if not isinstance(item, dict):
            return []
        item_type = item.get("type")
        if item_type == "message":
            out_idx = event.get("output_index")
            return self._reconcile_message_item(
                item,
                out_idx if isinstance(out_idx, int) and not isinstance(out_idx, bool) else None,
            )
        if item_type != "function_call":
            return []
        tool_index, chunks = self._announce_tool(item, event.get("output_index"))
        chunks.extend(
            self._reconcile_done_args(
                tool_index, item.get("arguments"), ensure_non_empty=True
            )
        )
        return chunks

    def _arguments_delta(self, event: dict) -> list[dict]:
        arguments = event.get("delta")
        if not isinstance(arguments, str):
            return []
        tool_index = self._resolve_tool_index(event)
        if tool_index is None:
            return []
        return self._emit_args_delta(tool_index, arguments)

    def _arguments_done(self, event: dict) -> list[dict]:
        tool_index = self._resolve_tool_index(event)
        if tool_index is None:
            return []
        return self._reconcile_done_args(
            tool_index, event.get("arguments"), ensure_non_empty=True
        )
