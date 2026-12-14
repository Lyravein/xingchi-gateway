"""Kompakasi item input Responses API agar tidak menabrak batas pesan upstream.

Fungsi murni tanpa I/O: melipat item lama menjadi blok transcript terstruktur
secara inkremental (Smart Folding) sambil menjaga pasangan tool call tetap utuh.
"""

from __future__ import annotations

import json

_FOLDED_PREFIX = "[Earlier conversation history"
_MAX_FOLDED_BLOCKS = 3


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


def _is_folded_block(item) -> bool:
    if not isinstance(item, dict) or item.get("role") != "user":
        return False
    text = _extract_item_text(item.get("content", ""))
    return text.startswith(_FOLDED_PREFIX)


def _strip_folded_header(text: str) -> str:
    if not text.startswith(_FOLDED_PREFIX):
        return text
    sep = text.find("\n\n")
    if sep != -1:
        return text[sep + 2:]
    return text


def _render_entry(item, tool_max_chars: int) -> tuple[str, str, str, int]:
    """Render satu item menjadi (teks, kind, call_id, raw_output_len)."""
    if isinstance(item, str):
        return (f"[User]: {item}" if item else ""), "message", "", 0
    if not isinstance(item, dict):
        return _clamp_middle(str(item), tool_max_chars), "message", "", 0

    item_type = item.get("type")
    if item_type == "function_call":
        name = item.get("name") or ""
        arguments = _json_compact(item.get("arguments", ""))
        return f"Assistant called tool `{name}` with args: {arguments}", "message", "", 0

    if item_type == "function_call_output":
        call_id = item.get("call_id") or ""
        raw_output = _json_compact(item.get("output", ""))
        clamped = _clamp_middle(raw_output, tool_max_chars)
        return (
            f"Tool output ({call_id}): {clamped}",
            "tool_output",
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
                return f"[Reasoning]: {joined}", "reasoning", "", len(joined)
        return "", "reasoning", "", 0

    role = item.get("role")
    text = _extract_item_text(item.get("content", ""))
    if role == "user":
        if text.startswith(_FOLDED_PREFIX):
            return _strip_folded_header(text), "message", "", 0
        return (f"[User]: {text}" if text else ""), "message", "", 0
    if role == "assistant":
        return (f"[Assistant]: {text}" if text else ""), "message", "", 0
    if role in ("system", "developer"):
        return (f"[System]: {text}" if text else ""), "message", "", 0

    raw = _json_compact(item)
    return _clamp_middle(raw, tool_max_chars), "message", "", 0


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


def _fallback_cut(items: list, target_cut: int, min_cut: int) -> int:
    total = len(items)
    lo = max(1, min_cut)
    hi = min(target_cut, total - 1)
    for candidate in range(hi, lo - 1, -1):
        item = items[candidate]
        if not (
            isinstance(item, dict)
            and item.get("type") == "function_call_output"
        ):
            return candidate
    return max(1, min(lo, total - 1))


def _joined_length(entries: list[list]) -> int:
    if not entries:
        return 0
    return sum(len(entry[0]) for entry in entries) + 2 * (len(entries) - 1)


def _apply_char_budget(entries: list[list], max_chars: int) -> list[str]:
    total_len = _joined_length(entries)
    if max_chars <= 0 or total_len <= max_chars:
        return [entry[0] for entry in entries]

    def set_text(entry: list, new_text: str) -> None:
        nonlocal total_len
        total_len += len(new_text) - len(entry[0])
        entry[0] = new_text

    # Fase 1: ringkas output tool paling tua terlebih dahulu menjadi 1 baris
    for entry in entries:
        if entry[1] == "tool_output":
            call_id, raw_len = entry[2], entry[3]
            set_text(
                entry,
                f"Tool output ({call_id}): [omitted earlier output, {raw_len} chars]",
            )
            if total_len <= max_chars:
                return [e[0] for e in entries]

    # Fase 1.5: ringkas entri reasoning lama sebelum memotong dialog user/assistant
    for entry in entries:
        if entry[1] == "reasoning" and len(entry[0]) > 48:
            set_text(entry, "[Reasoning]: [omitted]")
            if total_len <= max_chars:
                return [e[0] for e in entries]

    # Fase 2: clamp entri panjang selain entri pertama (tujuan awal), lalu entri pertama jika terpaksa
    for entry in entries[1:]:
        if len(entry[0]) > 800:
            set_text(entry, _clamp_middle(entry[0], 800))
            if total_len <= max_chars:
                return [e[0] for e in entries]
    if entries and len(entries[0][0]) > 800:
        set_text(entries[0], _clamp_middle(entries[0][0], 800))
        if total_len <= max_chars:
            return [e[0] for e in entries]

    # Fase 3: pertahankan entri pertama (tujuan awal) + entri terbaru yang muat
    if len(entries) <= 2:
        return [
            _clamp_middle(e[0], max(100, max_chars // max(1, len(entries))))
            for e in entries
        ]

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
    items: list,
    start: int,
    end: int,
    tool_max_chars: int,
    compact_max_chars: int = 60000,
) -> dict:
    entries: list[list] = []
    for item in items[start:end]:
        rendered, kind, call_id, raw_len = _render_entry(item, tool_max_chars)
        if rendered:
            entries.append([rendered, kind, call_id, raw_len])
    count = end - start
    if start == 0:
        header = (
            f"{_FOLDED_PREFIX} ({count} items compacted to stay "
            "within upstream message limits). Use the structured tool-calling API "
            "for any tool calls; do not imitate this summary format.]\n\n"
        )
    else:
        header = (
            f"{_FOLDED_PREFIX} segment ({count} items, #{start + 1}-{end} "
            "compacted to stay within upstream message limits). Use the structured "
            "tool-calling API for any tool calls; do not imitate this summary format.]\n\n"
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


def _compute_incremental_slices(
    items: list, max_items: int, chunk_size: int
) -> list[tuple[int, int]]:
    total = len(items)
    slices: list[tuple[int, int]] = []
    prev_cut = 0
    step = 1
    while prev_cut < total - 1:
        raw_target = min(max(prev_cut + 1, step * chunk_size), total - 1)
        next_cut = _find_clean_cut(items, raw_target)
        if next_cut >= total:
            min_tail = max(1, max_items - min(_MAX_FOLDED_BLOCKS, len(slices) + 1))
            next_cut = _fallback_cut(items, raw_target, max(prev_cut + 1, total - min_tail))
        if next_cut <= prev_cut or next_cut >= total:
            break
        slices.append((prev_cut, next_cut))
        prev_cut = next_cut
        step += 1
        blocks_after_coalesce = min(len(slices), _MAX_FOLDED_BLOCKS)
        if blocks_after_coalesce + (total - prev_cut) <= max_items:
            break
    if len(slices) > _MAX_FOLDED_BLOCKS:
        keep_tail = _MAX_FOLDED_BLOCKS - 1
        head_end = slices[-keep_tail - 1][1]
        slices = [(0, head_end), *slices[-keep_tail:]]
    return slices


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
                _folded_message(items, 0, total, tool_max_chars, compact_max_chars)
            ], total
        return items[-1:], total - 1

    min_fold = total - keep_budget
    chunk_size = max(1, max_items // 3)
    target_cut = ((min_fold + chunk_size - 1) // chunk_size) * chunk_size
    target_cut = min(target_cut, total - 1)

    if mode == "drop":
        cut = _find_clean_cut(items, target_cut)
        if cut >= total:
            cut = _fallback_cut(items, target_cut, min_fold)
        return items[cut:], cut

    if chunk_size >= 10:
        slices = _compute_incremental_slices(items, max_items, chunk_size)
        if slices:
            per_block_budget = (
                max(400, compact_max_chars // _MAX_FOLDED_BLOCKS)
                if compact_max_chars > 0
                else 0
            )
            folded_blocks = [
                _folded_message(
                    items, start, end, tool_max_chars, per_block_budget
                )
                for start, end in slices
            ]
            last_cut = slices[-1][1]
            return folded_blocks + items[last_cut:], last_cut

    cut = _find_clean_cut(items, target_cut)
    if cut >= total:
        cut = _fallback_cut(items, target_cut, min_fold)
    return [
        _folded_message(items, 0, cut, tool_max_chars, compact_max_chars)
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
_DEFAULT_PRUNE_BUCKET = 20


def _estimate_input_chars(items: list) -> int:
    total = 0
    for item in items:
        if isinstance(item, str):
            total += len(item)
            continue
        if not isinstance(item, dict):
            total += len(str(item))
            continue
        item_type = item.get("type")
        if item_type == "function_call_output":
            total += len(_json_compact(item.get("output", "")))
        elif item_type == "function_call":
            total += len(_json_compact(item.get("arguments", "")))
        elif "content" in item:
            total += len(_extract_item_text(item.get("content", "")))
        else:
            total += len(_json_compact(item))
    return total


def _leading_folded_count(items: list) -> int:
    idx = 0
    while idx < len(items):
        item = items[idx]
        if (
            isinstance(item, dict)
            and item.get("role") == "user"
            and _extract_item_text(item.get("content", "")).startswith(_FOLDED_PREFIX)
        ):
            idx += 1
        else:
            break
    return idx


def prune_old_tool_outputs(
    items: list,
    protect_chars: int = 160000,
    min_reclaim_chars: int = 40000,
    trigger_chars: int = 0,
    bucket_size: int = 0,
) -> tuple[list, int, int]:
    """Mask output tool lama secara cache-safe bila total input melewati ambang."""
    if protect_chars <= 0 or not isinstance(items, list) or not items:
        return items, 0, 0

    total_chars = _estimate_input_chars(items) if trigger_chars > 0 else 0
    if trigger_chars > 0 and total_chars <= trigger_chars:
        return items, 0, 0

    tail_start = _leading_folded_count(items)
    recent_chars = 0
    raw_cut = -1
    for idx in range(len(items) - 1, tail_start - 1, -1):
        item = items[idx]
        if not isinstance(item, dict) or item.get("type") != "function_call_output":
            continue
        raw_len = len(_json_compact(item.get("output", "")))
        if recent_chars < protect_chars:
            recent_chars += raw_len
            continue
        raw_cut = idx
        break

    if raw_cut < tail_start:
        return items, 0, 0

    cut_end = raw_cut + 1
    if bucket_size > 1:
        rel = cut_end - tail_start
        locked_rel = (rel // bucket_size) * bucket_size
        if locked_rel > 0:
            cut_end = tail_start + locked_rel
        elif trigger_chars <= 0 or total_chars <= int(trigger_chars * 1.5):
            return items, 0, 0

    candidates: list[tuple[int, str]] = []
    saved_chars = 0
    for idx in range(tail_start, cut_end):
        item = items[idx]
        if not isinstance(item, dict) or item.get("type") != "function_call_output":
            continue
        raw_output = _json_compact(item.get("output", ""))
        raw_len = len(raw_output)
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
