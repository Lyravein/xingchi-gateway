"""Per-request JSONL usage stats and aggregation for the admin dashboard.

Appends one record per completed model request and computes summary tables.
Performs no network I/O, never logs secrets, and reports write errors to stderr.
"""

from __future__ import annotations

import copy
import heapq
import json
import os
import sys
import threading
from datetime import date, datetime, timedelta, timezone

_LOCK = threading.Lock()
_CACHE_LOCK = threading.Lock()
_SUMMARY_CACHE: dict[tuple, dict] = {}
MAX_BYTES = 5_000_000
RECENT_LIMIT = 30
_ZERO = {
    "count": 0,
    "errors": 0,
    "compacted": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "cached_tokens": 0,
}


def _path(config) -> str:
    value = getattr(config, "stats_file", "")
    return value if isinstance(value, str) else ""


def _file_sig(path: str):
    try:
        st = os.stat(path)
        return (st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _permissions_600(path: str) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _rotate(path: str) -> None:
    try:
        if os.path.getsize(path) <= MAX_BYTES:
            return
    except OSError:
        return
    os.replace(path, path + ".1")


def record(config, entry: dict) -> None:
    path = _path(config)
    if not path:
        return
    try:
        line = json.dumps(
            entry, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8") + b"\n"
        with _LOCK:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            _rotate(path)
            fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
            _permissions_600(path)
            if os.path.exists(path + ".1"):
                _permissions_600(path + ".1")
    except Exception as exc:
        sys.stderr.write(f"stats: {exc}\n")


def _parse_entries(path: str):
    if not path:
        return
    for candidate in (path + ".1", path):
        try:
            with open(candidate, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        value = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(value, dict):
                        yield value
        except (FileNotFoundError, OSError, UnicodeDecodeError):
            continue


def _entries(path: str) -> list[dict]:
    return list(_parse_entries(path))


def _entry_date(entry: dict) -> date | None:
    stamp = entry.get("ts")
    if not isinstance(stamp, str):
        return None
    try:
        return date.fromisoformat(stamp[:10])
    except ValueError:
        return None


def _int(value) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _add(bucket: dict, entry: dict) -> None:
    group = entry.get("group")
    group = group if isinstance(group, str) and group else "default"
    model = entry.get("model")
    model = model if isinstance(model, str) else ""
    for target, name in ((bucket["groups"], group), (bucket["models"], model)):
        row = target.setdefault(name, dict(_ZERO))
        row["count"] += 1
        status = entry.get("status")
        if (
            (isinstance(status, int) and status >= 400)
            or bool(entry.get("error"))
            or bool(entry.get("error_type"))
        ):
            row["errors"] += 1
        if _int(entry.get("compacted")) > 0:
            row["compacted"] += 1
        row["prompt_tokens"] += _int(entry.get("prompt_tokens"))
        row["completion_tokens"] += _int(entry.get("completion_tokens"))
        row["cached_tokens"] += _int(entry.get("cached_tokens"))


def summarize(config, now: datetime | None = None) -> dict:
    path = _path(config)
    current = now or datetime.now(timezone.utc)
    today = current.date()
    if path:
        cache_key = (
            path,
            _file_sig(path + ".1"),
            _file_sig(path),
            today.isoformat(),
        )
        with _CACHE_LOCK:
            cached = _SUMMARY_CACHE.get(cache_key)
            if cached is not None:
                return copy.deepcopy(cached)
    else:
        cache_key = None

    week_start = today - timedelta(days=6)
    buckets = {
        "today": {"groups": {}, "models": {}},
        "last_7_days": {"groups": {}, "models": {}},
    }
    numbered_recent: list[tuple[str, int, dict]] = []
    for idx, entry in enumerate(_parse_entries(path)):
        day = _entry_date(entry)
        if day is None or day > today:
            continue
        if day == today:
            _add(buckets["today"], entry)
        if day >= week_start:
            _add(buckets["last_7_days"], entry)
        ts = entry.get("ts")
        numbered_recent.append((ts if isinstance(ts, str) else "", -idx, entry))

    top_recent = heapq.nlargest(
        RECENT_LIMIT, numbered_recent, key=lambda item: (item[0], item[1])
    )
    summary = {
        "enabled": bool(path),
        "today": buckets["today"],
        "last_7_days": buckets["last_7_days"],
        "recent": [item[2] for item in top_recent],
    }
    if cache_key is not None:
        with _CACHE_LOCK:
            if len(_SUMMARY_CACHE) >= 8:
                _SUMMARY_CACHE.clear()
            _SUMMARY_CACHE[cache_key] = copy.deepcopy(summary)
    return summary
