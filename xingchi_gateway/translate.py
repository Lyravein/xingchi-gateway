"""Chat Completions <-> Responses protocol translation.

Pure functions for request payloads, non-streaming responses, and SSE mapping.
Performs no I/O, reads no env vars, and touches no sockets.
"""

from __future__ import annotations

import hashlib
import uuid

from .config import DEFAULT_MODEL
from .stream_translate import (
    ChatStreamState,
    chat_usage_from_responses,
    json_string,
    response_created_value,
    stream_closed_chunk,
    stream_done_chunk,
)

DEFAULT_INSTRUCTIONS = "You are a helpful assistant."


def strip_instructions(value):
    if not isinstance(value, (dict, list)):
        return value
    result = {} if isinstance(value, dict) else []
    stack = [(value, result)]
    while stack:
        source, target = stack.pop()
        if isinstance(source, dict):
            for key, item in source.items():
                if key == "instructions":
                    continue
                if isinstance(item, dict):
                    child = {}
                    target[key] = child
                    stack.append((item, child))
                elif isinstance(item, list):
                    child = []
                    target[key] = child
                    stack.append((item, child))
                else:
                    target[key] = item
        else:
            for item in source:
                if isinstance(item, dict):
                    child = {}
                    target.append(child)
                    stack.append((item, child))
                elif isinstance(item, list):
                    child = []
                    target.append(child)
                    stack.append((item, child))
                else:
                    target.append(item)
    return result


def extract_text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for part in value:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    if isinstance(value, dict):
        text = value.get("text")
        if isinstance(text, str):
            return text
    return ""


def text_part(text: str) -> dict:
    return {"type": "input_text", "text": text}


def _message_item(role: str, text: str) -> dict:
    content_type = "output_text" if role == "assistant" else "input_text"
    return {"role": role, "content": [{"type": content_type, "text": text}]}


def _user_content_parts(content) -> list[dict]:
    if not isinstance(content, list):
        return [{"type": "input_text", "text": extract_text(content)}]

    result: list[dict] = []
    pending_text: list[str] = []

    def flush_text() -> None:
        if pending_text:
            result.append({"type": "input_text", "text": "".join(pending_text)})
            pending_text.clear()

    for part in content:
        if isinstance(part, str):
            pending_text.append(part)
            continue
        if not isinstance(part, dict):
            continue
        part_type = part.get("type")
        if part_type == "input_audio" and isinstance(part.get("input_audio"), dict):
            flush_text()
            result.append({"type": "input_audio", "input_audio": part["input_audio"]})
            continue
        if part_type == "image_url":
            image_field = part.get("image_url")
            url = (
                image_field.get("url")
                if isinstance(image_field, dict)
                else image_field
            )
            if isinstance(url, str) and url.startswith(("http://", "https://", "data:")):
                flush_text()
                image_item: dict = {"type": "input_image", "image_url": url}
                if isinstance(image_field, dict):
                    detail = image_field.get("detail")
                    if isinstance(detail, str) and detail:
                        image_item["detail"] = detail
                result.append(image_item)
            continue
        text = part.get("text")
        if isinstance(text, str):
            pending_text.append(text)

    flush_text()
    if not result:
        return [{"type": "input_text", "text": ""}]
    return result


def _normalize_call_args(value) -> str:
    raw = json_string(value)
    return raw if raw.strip() else "{}"


def _function_call_items(tool_calls: list) -> list[dict]:
    items = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        function = call.get("function")
        if not isinstance(function, dict):
            continue
        call_id = call.get("id") or call.get("call_id")
        name = function.get("name")
        items.append(
            {
                "type": "function_call",
                "call_id": call_id if isinstance(call_id, str) else "",
                "name": name if isinstance(name, str) else "",
                "arguments": _normalize_call_args(function.get("arguments", "")),
            }
        )
    return items


def _translate_tools(chat_tools: list) -> list[dict]:
    tools = []
    for tool in chat_tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function")
        if not isinstance(function, dict):
            continue
        responses_tool: dict = {
            "type": "function",
            "name": function.get("name"),
        }
        if function.get("description") is not None:
            responses_tool["description"] = function["description"]
        if function.get("parameters") is not None:
            responses_tool["parameters"] = function["parameters"]
        if "strict" in function:
            responses_tool["strict"] = function["strict"]
        elif "strict" in tool:
            responses_tool["strict"] = tool["strict"]
        tools.append(responses_tool)
    return tools


def _message_to_items(message: dict) -> tuple[list[str], list[dict]]:
    role = message.get("role")
    content = message.get("content", "")

    if role in ("system", "developer"):
        text = extract_text(content)
        return ([text], []) if text else ([], [])

    if role == "user":
        return ([], [{"role": "user", "content": _user_content_parts(content)}])

    if role == "assistant":
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            items = []
            text = extract_text(content)
            if text:
                items.append(_message_item("assistant", text))
            items.extend(_function_call_items(tool_calls))
            return [], items
        return ([], [_message_item("assistant", extract_text(content))])

    if role == "tool":
        call_id = message.get("tool_call_id") or message.get("call_id")
        return (
            [],
            [
                {
                    "type": "function_call_output",
                    "call_id": call_id if isinstance(call_id, str) else "",
                    "output": json_string(content),
                }
            ],
        )

    return [], []


def _translate_tool_choice(value):
    if (
        isinstance(value, dict)
        and value.get("type") == "function"
        and isinstance(value.get("function"), dict)
    ):
        name = value["function"].get("name")
        if isinstance(name, str) and name:
            return {"type": "function", "name": name}
    return value


def _translate_response_format(value) -> dict | None:
    if not isinstance(value, dict):
        return None
    fmt_type = value.get("type")
    if fmt_type in ("text", "json_object"):
        return {"format": {"type": fmt_type}}
    if fmt_type == "json_schema" and isinstance(value.get("json_schema"), dict):
        schema_spec = value["json_schema"]
        fmt: dict = {"type": "json_schema"}
        for field in ("name", "description", "schema", "strict"):
            if field in schema_spec:
                fmt[field] = schema_spec[field]
        return {"format": fmt}
    return None


def sanitize_tool_pairs_checked(items: list) -> tuple[list, bool]:
    """Pastikan pasangan function_call/output valid; kembalikan (items, changed)."""
    if not isinstance(items, list):
        return items, False

    call_positions: dict[str, list[int]] = {}
    output_positions: dict[str, list[int]] = {}
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "function_call":
            call_id = item.get("call_id") or item.get("id")
            if isinstance(call_id, str) and call_id:
                call_positions.setdefault(call_id, []).append(idx)
        elif item_type == "function_call_output":
            call_id = item.get("call_id")
            if isinstance(call_id, str) and call_id:
                output_positions.setdefault(call_id, []).append(idx)

    matched_calls: set[int] = set()
    matched_outputs: set[int] = set()
    for call_id, positions in call_positions.items():
        outputs = output_positions.get(call_id, [])
        output_cursor = 0
        for call_idx in positions:
            while output_cursor < len(outputs) and outputs[output_cursor] < call_idx:
                output_cursor += 1
            if output_cursor < len(outputs):
                matched_calls.add(call_idx)
                matched_outputs.add(outputs[output_cursor])
                output_cursor += 1

    sanitized: list = []
    changed = False
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            sanitized.append(item)
            continue
        item_type = item.get("type")
        if item_type == "function_call":
            raw_cid = item.get("call_id") or item.get("id")
            valid_raw = isinstance(raw_cid, str) and bool(raw_cid)
            call_id = raw_cid if valid_raw else f"call_hist_{idx}"
            if idx not in matched_calls:
                positions = call_positions.get(call_id) or []
                first_for_id = not valid_raw or not positions or positions[0] == idx
                if not first_for_id:
                    changed = True
                    continue
            norm_args = _normalize_call_args(item.get("arguments", ""))
            if item.get("call_id") == call_id and item.get("arguments") == norm_args:
                sanitized.append(item)
            else:
                changed = True
                cleaned = dict(item)
                cleaned["call_id"] = call_id
                cleaned["arguments"] = norm_args
                sanitized.append(cleaned)
            if idx not in matched_calls:
                changed = True
                sanitized.append(
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": "[Tool execution cancelled or no output recorded]",
                    }
                )
        elif item_type == "function_call_output":
            call_id = item.get("call_id")
            if idx in matched_outputs:
                sanitized.append(item)
            elif isinstance(call_id, str) and call_id in call_positions:
                changed = True
            else:
                changed = True
                cid = call_id if isinstance(call_id, str) and call_id else "unknown"
                output_text = json_string(item.get("output", ""))
                sanitized.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": f"Tool output ({cid}): {output_text}",
                            }
                        ],
                    }
                )
        else:
            sanitized.append(item)
    return (sanitized, True) if changed else (items, False)


def sanitize_tool_pairs(items: list) -> list:
    """Pastikan pasangan function_call dan function_call_output selalu valid."""
    return sanitize_tool_pairs_checked(items)[0]


def derive_prompt_cache_key(
    model: str, instructions: str, input_items: list
) -> str:
    """Derive a deterministic UUID prompt_cache_key from full turn-0 context."""
    hasher = hashlib.sha256()
    model_text = model if isinstance(model, str) else ("" if model is None else str(model))
    instructions_text = (
        instructions
        if isinstance(instructions, str)
        else ("" if instructions is None else str(instructions))
    )
    hasher.update(model_text.encode("utf-8", "replace"))
    hasher.update(b"\x00")
    hasher.update(instructions_text.encode("utf-8", "replace"))
    if isinstance(input_items, list):
        for item in input_items:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            role = item.get("role")
            if role == "assistant" or item_type in ("function_call", "function_call_output"):
                break
            if role == "user":
                text = extract_text(item.get("content", "")).strip()
                if text and not text.startswith("[Earlier conversation history"):
                    hasher.update(b"\x00")
                    hasher.update(text.encode("utf-8", "replace"))
                content = item.get("content")
                if isinstance(content, list):
                    for part in content:
                        if not isinstance(part, dict):
                            continue
                        if part.get("type") != "input_image":
                            continue
                        image_url = part.get("image_url")
                        if isinstance(image_url, str):
                            hasher.update(b"\x00image:")
                            hasher.update(image_url.encode("utf-8", "replace"))
                        file_id = part.get("file_id")
                        if isinstance(file_id, str):
                            hasher.update(b"\x00file_id:")
                            hasher.update(file_id.encode("utf-8", "replace"))
                        detail = part.get("detail")
                        if isinstance(detail, str):
                            hasher.update(b"\x00detail:")
                            hasher.update(detail.encode("utf-8", "replace"))
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"session:{hasher.hexdigest()}"))


def translate_chat_request(body: dict) -> dict:
    model = body.get("model")
    if model is not None and not isinstance(model, str):
        raise ValueError("model must be a string")
    messages = body.get("messages")
    if not isinstance(messages, list):
        messages = []

    instruction_parts: list[str] = []
    input_items: list[dict] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        instructions, items = _message_to_items(message)
        instruction_parts.extend(instructions)
        input_items.extend(items)
    input_items, _ = sanitize_tool_pairs_checked(input_items)

    responses_body: dict = {
        "model": model or DEFAULT_MODEL,
        "input": input_items,
    }
    responses_body["instructions"] = (
        "\n\n".join(instruction_parts) if instruction_parts else DEFAULT_INSTRUCTIONS
    )

    if "max_completion_tokens" in body:
        responses_body["max_output_tokens"] = body["max_completion_tokens"]
    elif "max_tokens" in body:
        responses_body["max_output_tokens"] = body["max_tokens"]

    for key in (
        "temperature",
        "top_p",
        "parallel_tool_calls",
        "stream",
    ):
        if key in body:
            responses_body[key] = body[key]

    if "tool_choice" in body:
        responses_body["tool_choice"] = _translate_tool_choice(body["tool_choice"])

    reasoning_effort = body.get("reasoning_effort")
    if isinstance(reasoning_effort, str) and reasoning_effort.strip():
        responses_body["reasoning"] = {"effort": reasoning_effort.strip()}

    text_format = _translate_response_format(body.get("response_format"))
    if text_format is not None:
        responses_body["text"] = text_format

    chat_tools = body.get("tools")
    if isinstance(chat_tools, list):
        responses_body["tools"] = _translate_tools(chat_tools)

    explicit_cache_key = body.get("prompt_cache_key") or body.get("user")
    if isinstance(explicit_cache_key, str) and explicit_cache_key.strip():
        responses_body["prompt_cache_key"] = explicit_cache_key.strip()
    else:
        responses_body["prompt_cache_key"] = derive_prompt_cache_key(
            responses_body["model"],
            responses_body["instructions"],
            input_items,
        )

    return responses_body


def response_finish_reason(response: dict) -> str:
    output = response.get("output")
    if isinstance(output, list):
        for item in output:
            if isinstance(item, dict) and item.get("type") == "function_call":
                return "tool_calls"

    incomplete = response.get("incomplete_details")
    if isinstance(incomplete, dict):
        reason = incomplete.get("reason")
        if reason == "content_filter":
            return "content_filter"
        if reason == "max_output_tokens":
            return "length"
    if response.get("status") == "incomplete":
        if incomplete is not None and isinstance(incomplete, dict):
            if incomplete.get("reason") == "content_filter":
                return "content_filter"
            if incomplete.get("reason") == "max_output_tokens":
                return "length"
        return "length"
    return "stop"


def _collect_message_text(item: dict) -> list[str]:
    parts: list[str] = []
    content = item.get("content")
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") in ("output_text", "text"):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
    elif isinstance(content, str):
        parts.append(content)
    return parts


def _collect_refusal_text(item: dict) -> str:
    parts: list[str] = []
    content = item.get("content")
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "refusal":
                continue
            text = part.get("refusal") or part.get("text")
            if isinstance(text, str) and text:
                parts.append(text)
    return "".join(parts)


def _collect_function_call(item: dict) -> dict:
    call_id = item.get("call_id") or item.get("id")
    return {
        "id": call_id if isinstance(call_id, str) else "",
        "type": "function",
        "function": {
            "name": item.get("name", ""),
            "arguments": json_string(item.get("arguments", "")),
        },
    }


def translate_responses_to_chat(response: dict, fallback_model: str) -> dict:
    response = strip_instructions(response)
    text_parts: list[str] = []
    refusal_parts: list[str] = []
    tool_calls: list[dict] = []

    output = response.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "message":
                text_parts.extend(_collect_message_text(item))
                refusal_text = _collect_refusal_text(item)
                if refusal_text:
                    refusal_parts.append(refusal_text)
            elif item_type == "output_text":
                text = item.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
            elif item_type == "function_call":
                tool_calls.append(_collect_function_call(item))

    if not text_parts:
        output_text = response.get("output_text")
        if isinstance(output_text, str):
            text_parts.append(output_text)

    message: dict = {"role": "assistant", "content": "".join(text_parts)}
    refusal_text = "".join(refusal_parts)
    if refusal_text:
        message["refusal"] = refusal_text
    if tool_calls:
        message["tool_calls"] = tool_calls

    created = response_created_value(
        response.get("created_at", response.get("created", 0))
    )
    return {
        "id": response.get("id", ""),
        "object": "chat.completion",
        "created": created,
        "model": response.get("model", fallback_model),
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": response_finish_reason(response),
            }
        ],
        "usage": chat_usage_from_responses(response.get("usage")),
    }
