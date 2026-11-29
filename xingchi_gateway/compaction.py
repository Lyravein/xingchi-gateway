"""Kompakasi item input Responses API agar tidak menabrak batas pesan upstream.

Fungsi murni tanpa I/O: melipat item lama menjadi satu pesan transcript
terstruktur (Smart Folding) sambil menjaga pasangan tool call tetap utuh.
"""

from __future__ import annotations

import json


def is_input_limit_error(status: int, code: object, message: str) -> bool:
    """Deteksi respons 400 upstream akibat batas giliran sesi tercapai."""
    if status != 400:
        return False
    if code == "session_turn_limit_exceeded":
        return True
    text = message if isinstance(message, str) else ""
    return "model turns" in text.lower() or "达到上限" in text


def is_agent_payload(body: dict) -> bool:
    """True bila payload membawa tools atau item function_call."""
    if not isinstance(body, dict):
        return False
    tools = body.get("tools")
    if isinstance(tools, list) and len(tools) > 0:
        return True
    items = body.get("input")
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict) and item.get("type") in (
                "function_call",
                "function_call_output",
            ):
                return True
    return False


def _clamp_middle(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    omitted = len(text) - max_chars
    tail_part = text[-tail:] if tail > 0 else ""
    return f"{text[:head]}\n... [truncated {omitted} chars] ...\n{tail_part}"


def _extract_item_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                ptype = part.get("type", "")
                if ptype in ("input_image", "image_url"):
                    parts.append("[image]")
                    continue
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    if isinstance(content, dict):
        text = content.get("text")
        if isinstance(text, str):
            return text
    return ""


def _json_compact(value) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return str(value)


def _render_item(item, tool_max_chars: int) -> str:
    if isinstance(item, str):
        return f"[User]: {item}" if item else ""
    if not isinstance(item, dict):
        return _clamp_middle(str(item), tool_max_chars)

    item_type = item.get("type")
    if item_type == "function_call":
        name = item.get("name") or ""
        arguments = _json_compact(item.get("arguments", ""))
        return f"[Assistant tool_call {name}({arguments})]"

    if item_type == "function_call_output":
        call_id = item.get("call_id") or ""
        output = _clamp_middle(_json_compact(item.get("output", "")), tool_max_chars)
        return f"[Tool result ({call_id}): {output}]"

    if item_type == "reasoning":
        summary = item.get("summary")
        if isinstance(summary, list):
            texts = [
                part.get("text", "")
                for part in summary
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            joined = "".join(texts).strip()
            if joined:
                return f"[Reasoning]: {joined}"
        return ""

    role = item.get("role")
    text = _extract_item_text(item.get("content", ""))
    if role == "user":
        return f"[User]: {text}" if text else ""
    if role == "assistant":
        return f"[Assistant]: {text}" if text else ""
    if role in ("system", "developer"):
        return f"[System]: {text}" if text else ""

    raw = _json_compact(item)
    return _clamp_middle(raw, tool_max_chars)


def _find_clean_cut(items: list, target_cut: int) -> int:
    """Geser titik potong agar pasangan function_call dan output tidak terpisah."""
    cut = target_cut
    total = len(items)
    while cut < total:
        folded_call_ids = {
            item.get("call_id")
            for item in items[:cut]
            if isinstance(item, dict)
            and item.get("type") == "function_call"
            and isinstance(item.get("call_id"), str)
            and item.get("call_id")
        }
        furthest = -1
        if folded_call_ids:
            for idx in range(cut, total):
                item = items[idx]
                if (
                    isinstance(item, dict)
                    and item.get("type") == "function_call_output"
                    and item.get("call_id") in folded_call_ids
                ):
                    furthest = idx
        if furthest >= cut:
            cut = furthest + 1
            continue
        while (
            cut < total
            and isinstance(items[cut], dict)
            and items[cut].get("type") == "function_call_output"
        ):
            cut += 1
        break
    return cut


def _folded_message(items: list, cut: int, tool_max_chars: int) -> dict:
    lines = []
    for item in items[:cut]:
        rendered = _render_item(item, tool_max_chars)
        if rendered:
            lines.append(rendered)
    body = "\n\n".join(lines) if lines else "(empty)"
    return {
        "role": "user",
        "content": [
            {
                "type": "input_text",
                "text": (
                    f"[Earlier conversation history ({cut} items compacted to stay "
                    "within upstream message limits). Continue using both this "
                    "history and the recent messages that follow.]\n\n"
                    + body
                ),
            }
        ],
    }


def compact_input_items(
    items: list,
    max_items: int,
    mode: str = "fold",
    tool_max_chars: int = 4000,
) -> tuple[list, int]:
    """Ringkas atau pangkas item input awal bila jumlahnya melampaui max_items."""
    if (
        mode == "off"
        or max_items <= 0
        or not isinstance(items, list)
        or len(items) <= max_items
    ):
        return items, 0

    keep_budget = max_items - 1 if mode == "fold" else max_items
    total = len(items)
    if keep_budget <= 0:
        if mode == "fold":
            return [_folded_message(items, total, tool_max_chars)], total
        return items[-1:], total - 1

    min_fold = total - keep_budget
    chunk_size = max(1, max_items // 3)
    target_cut = ((min_fold + chunk_size - 1) // chunk_size) * chunk_size
    target_cut = min(target_cut, total - 1)
    cut = _find_clean_cut(items, target_cut)

    if mode == "drop":
        if cut >= total:
            fallback = min_fold
            for candidate in range(min(target_cut, total - 1), min_fold - 1, -1):
                item = items[candidate]
                if not (
                    isinstance(item, dict)
                    and item.get("type") == "function_call_output"
                ):
                    fallback = candidate
                    break
            cut = fallback
        return items[cut:], cut

    return [_folded_message(items, cut, tool_max_chars)] + items[cut:], cut


def compact_responses_body(
    body: dict,
    max_items: int,
    mode: str = "fold",
    tool_max_chars: int = 4000,
) -> tuple[dict, int]:
    """Kompakasi array input pada payload Responses API bila diperlukan."""
    if not isinstance(body, dict) or not isinstance(body.get("input"), list):
        return body, 0
    compacted, folded = compact_input_items(
        body["input"],
        max_items=max_items,
        mode=mode,
        tool_max_chars=tool_max_chars,
    )
    if folded == 0:
        return body, 0
    updated = dict(body)
    updated["input"] = compacted
    return updated, folded
