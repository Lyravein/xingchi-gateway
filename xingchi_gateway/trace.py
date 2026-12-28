"""Request tracing, debug dump hooks, and usage stats recording.

Provides RequestTrace, token and message-shape extraction helpers, and
TraceMixin for ProxyMixin. Does not touch upstream networks or client sockets.
"""

from __future__ import annotations

import re
import time

from . import debugdump, stats

_SECRET_PATTERN = re.compile(r"(?:sk-[A-Za-z0-9_-]{8,}|Bearer\s+\S+)")


def _tokens(usage, prompt_key: str, completion_key: str):
    if not isinstance(usage, dict):
        return None, None
    prompt = usage.get(prompt_key)
    completion = usage.get(completion_key)
    return (
        prompt if isinstance(prompt, int) and not isinstance(prompt, bool) else None,
        completion if isinstance(completion, int) and not isinstance(completion, bool) else None,
    )


def _cached_tokens(usage) -> int | None:
    if not isinstance(usage, dict):
        return None
    for detail_key in ("input_tokens_details", "prompt_tokens_details"):
        details = usage.get(detail_key)
        if isinstance(details, dict):
            cached = details.get("cached_tokens")
            if isinstance(cached, int) and not isinstance(cached, bool):
                return cached
    return None


def _text_len(value) -> int:
    if isinstance(value, str):
        return len(value)
    if isinstance(value, list):
        total = 0
        for part in value:
            if isinstance(part, str):
                total += len(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    total += len(text)
        return total
    if isinstance(value, dict):
        text = value.get("text")
        if isinstance(text, str):
            return len(text)
    return 0


def summarize_request_messages(
    responses_body: dict, chat_body: dict | None = None
) -> dict:
    """Count messages, model turns, tool calls/outputs, tools, and chars cleanly."""
    items = responses_body.get("input") if isinstance(responses_body, dict) else None
    tools = responses_body.get("tools") if isinstance(responses_body, dict) else None
    instructions = (
        responses_body.get("instructions") if isinstance(responses_body, dict) else None
    )

    msg_chars = len(instructions) if isinstance(instructions, str) else 0
    tools_count = len(tools) if isinstance(tools, list) else 0
    user_msgs = 0
    tool_calls = 0
    tool_outputs = 0
    assistant_turns = 0

    if isinstance(items, str):
        input_items = 1 if items else 0
        user_msgs = 1 if items else 0
        msg_chars += len(items)
    elif isinstance(items, list):
        input_items = len(items)
        prev_was_assistant_or_call = False
        for item in items:
            if isinstance(item, str):
                user_msgs += 1
                msg_chars += len(item)
                prev_was_assistant_or_call = False
                continue
            if not isinstance(item, dict):
                prev_was_assistant_or_call = False
                continue
            item_type = item.get("type")
            if item_type == "function_call":
                tool_calls += 1
                args = item.get("arguments")
                if isinstance(args, str):
                    msg_chars += len(args)
                if not prev_was_assistant_or_call:
                    assistant_turns += 1
                prev_was_assistant_or_call = True
                continue
            if item_type == "function_call_output":
                tool_outputs += 1
                out = item.get("output")
                if isinstance(out, str):
                    msg_chars += len(out)
                prev_was_assistant_or_call = False
                continue
            role = item.get("role")
            if role == "user":
                user_msgs += 1
                msg_chars += _text_len(item.get("content"))
                prev_was_assistant_or_call = False
            elif role == "assistant":
                assistant_turns += 1
                msg_chars += _text_len(item.get("content"))
                prev_was_assistant_or_call = True
            else:
                msg_chars += _text_len(item.get("content"))
                prev_was_assistant_or_call = False
    else:
        input_items = 0

    if isinstance(chat_body, dict) and isinstance(chat_body.get("messages"), list):
        assistant_turns = sum(
            1
            for m in chat_body["messages"]
            if isinstance(m, dict) and m.get("role") == "assistant"
        )

    return {
        "input_items": input_items,
        "user_msgs": user_msgs,
        "assistant_turns": assistant_turns,
        "tool_calls": tool_calls,
        "tool_outputs": tool_outputs,
        "tools_count": tools_count,
        "msg_chars": msg_chars,
    }


def _sanitize_error(message: str, code=None) -> str:
    text = message.strip() if isinstance(message, str) else ""
    code_str = code.strip() if isinstance(code, str) else ""
    if code_str and code_str not in text:
        combined = f"{code_str}: {text}" if text else code_str
    else:
        combined = text
    combined = " ".join(combined.split())
    combined = _SECRET_PATTERN.sub("[redacted]", combined)
    return combined[:160]


def sanitize_error_message(message: str, code=None) -> str:
    """Public wrapper around the trace error sanitizer."""
    return _sanitize_error(message, code)


class RequestTrace:
    """Per-request observability state: route context, dump id, timing, tokens, messages."""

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
        self.cached_tokens = None
        self.compacted = 0
        self.input_items: int | None = None
        self.user_msgs: int | None = None
        self.assistant_turns: int | None = None
        self.tool_calls: int | None = None
        self.tool_outputs: int | None = None
        self.tools_count: int | None = None
        self.msg_chars: int | None = None
        self.session_tag: str = ""
        self.upstream_headers: dict[str, str] = {}
        self.error: str = ""


class TraceMixin:
    """Request observability mixin for debug dumps and usage stats."""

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

    def capture_request_meta(
        self,
        trace: RequestTrace,
        responses_body: dict,
        chat_body: dict | None = None,
        session_id: str | None = None,
    ) -> None:
        meta = summarize_request_messages(responses_body, chat_body)
        trace.input_items = meta["input_items"]
        trace.user_msgs = meta["user_msgs"]
        trace.assistant_turns = meta["assistant_turns"]
        trace.tool_calls = meta["tool_calls"]
        trace.tool_outputs = meta["tool_outputs"]
        trace.tools_count = meta["tools_count"]
        trace.msg_chars = meta["msg_chars"]
        if isinstance(session_id, str) and session_id:
            trace.session_tag = session_id[:8]

    def capture_error(
        self, trace: RequestTrace | None, message: str, code=None
    ) -> None:
        if trace is None:
            return
        sanitized = _sanitize_error(message, code)
        if sanitized:
            trace.error = sanitized

    def finish_trace(self, trace: RequestTrace) -> None:
        duration = time.monotonic() - trace.started
        record_obj: dict = {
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
            "cached_tokens": trace.cached_tokens,
            "compacted": trace.compacted,
            "key_label": trace.context["key_label"],
        }
        if trace.input_items is not None:
            record_obj["input_items"] = trace.input_items
            record_obj["user_msgs"] = trace.user_msgs
            record_obj["assistant_turns"] = trace.assistant_turns
            record_obj["tool_calls"] = trace.tool_calls
            record_obj["tool_outputs"] = trace.tool_outputs
            record_obj["tools_count"] = trace.tools_count
            record_obj["msg_chars"] = trace.msg_chars
        if trace.session_tag:
            record_obj["session_tag"] = trace.session_tag
        if trace.upstream_headers:
            record_obj["upstream_headers"] = trace.upstream_headers
        if trace.error:
            record_obj["error"] = trace.error
        stats.record(trace.config, record_obj)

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
        self,
        trace: RequestTrace,
        body=None,
        stream: bool = False,
        truncated: bool = False,
        status: int | None = None,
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
            trace.cached_tokens = _cached_tokens(usage)
