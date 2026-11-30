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


def _render_entry(item, tool_max_chars: int) -> tuple[str, bool, str, int]:
    """Render satu item menjadi (teks, is_tool_output, call_id, raw_output_len)."""
    if isinstance(item, str):
        return (f"[User]: {item}" if item else ""), False, "", 0
    if not isinstance(item, dict):
        return _clamp_middle(str(item), tool_max_chars), False, "", 0

    item_type = item.get("type")
    if item_type == "function_call":
        name = item.get("name") or ""
        arguments = _json_compact(item.get("arguments", ""))
        return f"Assistant called tool `{name}` with args: {arguments}", False, "", 0

    if item_type == "function_call_output":
        call_id = item.get("call_id") or ""
        raw_output = _json_compact(item.get("output", ""))
        clamped = _clamp_middle(raw_output, tool_max_chars)
        return (
            f"Tool output ({call_id}): {clamped}",
            True,
            call_id,
            len(raw_output),
        )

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
                return f"[Reasoning]: {joined}", False, "", 0
        return "", False, "", 0

    role = item.get("role")
    text = _extract_item_text(item.get("content", ""))
    if role == "user":
        return (f"[User]: {text}" if text else ""), False, "", 0
    if role == "assistant":
        return (f"[Assistant]: {text}" if text else ""), False, "", 0
    if role in ("system", "developer"):
        return (f"[System]: {text}" if text else ""), False, "", 0

    raw = _json_compact(item)
    return _clamp_middle(raw, tool_max_chars), False, "", 0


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


def _joined_length(entries: list[list]) -> int:
    if not entries:
        return 0
    return sum(len(entry[0]) for entry in entries) + 2 * (len(entries) - 1)


def _apply_char_budget(entries: list[list], max_chars: int) -> list[str]:
    if max_chars <= 0 or _joined_length(entries) <= max_chars:
        return [entry[0] for entry in entries]

    # Fase 1: ringkas output tool paling tua terlebih dahulu menjadi 1 baris
    for entry in entries:
        if entry[1]:
            call_id, raw_len = entry[2], entry[3]
            entry[0] = f"Tool output ({call_id}): [omitted earlier output, {raw_len} chars]"
            if _joined_length(entries) <= max_chars:
                return [e[0] for e in entries]

    # Fase 2: clamp entri panjang paling tua jika masih melewati budget
    for entry in entries:
        if len(entry[0]) > 800:
            entry[0] = _clamp_middle(entry[0], 800)
            if _joined_length(entries) <= max_chars:
                return [e[0] for e in entries]

    # Fase 3: pertahankan entri pertama (tujuan awal) + entri terbaru yang muat
    if len(entries) <= 2:
        return [_clamp_middle(e[0], max(100, max_chars // max(1, len(entries)))) for e in entries]

    first = entries[0][0]
    tail_texts: list[str] = []
    budget = max_chars - len(first) - 48
    for entry in reversed(entries[1:]):
        text = entry[0]
        cost = len(text) + 2
        if budget - cost < 0 and tail_texts:
            break
        tail_texts.append(text)
        budget -= cost
    tail_texts.reverse()
    dropped = max(0, len(entries) - 1 - len(tail_texts))
    if dropped > 0:
        return [first, f"[... omitted {dropped} older items ...]", *tail_texts]
    return [first, *tail_texts]


def _folded_message(
    items: list, cut: int, tool_max_chars: int, compact_max_chars: int = 60000
) -> dict:
    entries: list[list] = []
    for item in items[:cut]:
        rendered, is_tool_output, call_id, raw_len = _render_entry(
            item, tool_max_chars
        )
        if rendered:
            entries.append([rendered, is_tool_output, call_id, raw_len])
    header = (
        f"[Earlier conversation history ({cut} items compacted to stay "
        "within upstream message limits). Use the structured tool-calling API "
        "for any tool calls; do not imitate this summary format.]\n\n"
    )
    if not entries:
        body = "(empty)"
    else:
        body_budget = (
            max(400, compact_max_chars - len(header))
            if compact_max_chars > 0
            else 0
        )
        lines = _apply_char_budget(entries, body_budget)
        body = "\n\n".join(lines)
    return {
        "role": "user",
        "content": [
            {
                "type": "input_text",
                "text": header + body,
            }
        ],
    }


def compact_input_items(
    items: list,
    max_items: int,
    mode: str = "fold",
    tool_max_chars: int = 4000,
    compact_max_chars: int = 60000,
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
            return [
                _folded_message(items, total, tool_max_chars, compact_max_chars)
            ], total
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

    return [
        _folded_message(items, cut, tool_max_chars, compact_max_chars)
    ] + items[cut:], cut


def compact_responses_body(
    body: dict,
    max_items: int,
    mode: str = "fold",
    tool_max_chars: int = 4000,
    compact_max_chars: int = 60000,
) -> tuple[dict, int]:
    """Kompakasi array input pada payload Responses API bila diperlukan."""
    if not isinstance(body, dict) or not isinstance(body.get("input"), list):
        return body, 0
    compacted, folded = compact_input_items(
        body["input"],
        max_items=max_items,
        mode=mode,
        tool_max_chars=tool_max_chars,
        compact_max_chars=compact_max_chars,
    )
    if folded == 0:
        return body, 0
    updated = dict(body)
    updated["input"] = compacted
    return updated, folded


_PRUNED_PREFIX = "[Pruned earlier tool output"


def prune_old_tool_outputs(
    items: list,
    protect_chars: int = 120000,
    min_reclaim_chars: int = 40000,
) -> tuple[list, int, int]:
    """Mask output tool lama di luar buffer terbaru untuk menjaga ukuran token."""
    if protect_chars <= 0 or not isinstance(items, list) or not items:
        return items, 0, 0

    recent_chars = 0
    candidates: list[tuple[int, str]] = []
    saved_chars = 0

    for idx in range(len(items) - 1, -1, -1):
        item = items[idx]
        if not isinstance(item, dict) or item.get("type") != "function_call_output":
            continue
        raw_output = _json_compact(item.get("output", ""))
        raw_len = len(raw_output)
        if recent_chars < protect_chars:
            recent_chars += raw_len
            continue
        if raw_len <= 600 or raw_output.startswith(_PRUNED_PREFIX):
            continue
        placeholder = (
            f"{_PRUNED_PREFIX} ({raw_len} chars) to keep session fast; "
            "re-run tool if needed]"
        )
        saved = raw_len - len(placeholder)
        if saved > 0:
            candidates.append((idx, placeholder))
            saved_chars += saved

    if not candidates or (min_reclaim_chars > 0 and saved_chars < min_reclaim_chars):
        return items, 0, 0

    updated = list(items)
    for idx, placeholder in candidates:
        entry = dict(updated[idx])
        entry["output"] = placeholder
        updated[idx] = entry
    return updated, len(candidates), saved_chars
