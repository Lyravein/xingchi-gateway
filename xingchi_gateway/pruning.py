"""Cache-safe pruning of older tool outputs in Responses API input arrays.

Pure functions with no I/O: masks oversized old function_call_output payloads
once total input size crosses the configured threshold, using a front-aligned
fixed bucket boundary so the cached conversation prefix stays stable.
"""

from __future__ import annotations

import json

_FOLDED_PREFIX = "[Earlier conversation history"
_PRUNED_PREFIX = "[Pruned earlier tool output"
_DEFAULT_PRUNE_BUCKET = 20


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
    """Mask older tool outputs in a cache-safe way once total input passes trigger_chars."""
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
