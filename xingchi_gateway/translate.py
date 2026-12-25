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
    if isinstance(value, dict):
        return {
            key: strip_instructions(item)
            for key, item in value.items()
            if key != "instructions"
        }
    if isinstance(value, list):
        return [strip_instructions(item) for item in value]
    return value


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

    seen_calls: set[str] = set()
    answered_calls: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "function_call":
            call_id = item.get("call_id") or item.get("id")
            if isinstance(call_id, str) and call_id:
                seen_calls.add(call_id)
        elif item_type == "function_call_output":
            call_id = item.get("call_id")
            if isinstance(call_id, str) and call_id in seen_calls:
                answered_calls.add(call_id)

    sanitized: list = []
    emitted_calls: set[str] = set()
    emitted_outputs: set[str] = set()
    changed = False
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            sanitized.append(item)
            continue
        item_type = item.get("type")
        if item_type == "function_call":
            raw_cid = item.get("call_id") or item.get("id")
            call_id = (
                raw_cid
                if isinstance(raw_cid, str) and raw_cid
                else f"call_hist_{idx}"
            )
            norm_args = _normalize_call_args(item.get("arguments", ""))
            if item.get("call_id") == call_id and item.get("arguments") == norm_args:
                sanitized.append(item)
            else:
                changed = True
                cleaned = dict(item)
                cleaned["call_id"] = call_id
                cleaned["arguments"] = norm_args
                sanitized.append(cleaned)
            emitted_calls.add(call_id)
            if call_id not in answered_calls:
                changed = True
                emitted_outputs.add(call_id)
                sanitized.append(
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": "[Tool execution cancelled or no output recorded]",
                    }
                )
        elif item_type == "function_call_output":
            call_id = item.get("call_id")
            if (
                isinstance(call_id, str)
                and call_id in emitted_calls
                and call_id not in emitted_outputs
            ):
                emitted_outputs.add(call_id)
                sanitized.append(item)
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
    hasher.update(model.encode("utf-8", "replace"))
    hasher.update(b"\x00")
    hasher.update(instructions.encode("utf-8", "replace"))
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
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"session:{hasher.hexdigest()}"))


def translate_chat_request(body: dict) -> dict:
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
        "model": body.get("model") or DEFAULT_MODEL,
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
        if incomplete.get("reason") == "max_output_tokens":
            return "length"
    if response.get("status") == "incomplete":
        if incomplete is not None and isinstance(incomplete, dict):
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
    tool_calls: list[dict] = []

    output = response.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "message":
                text_parts.extend(_collect_message_text(item))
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
