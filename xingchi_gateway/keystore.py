"""Upstream API key storage and round-robin selection with hot reload.

Uses a thread lock for file persistence and round-robin counters; performs no
network I/O. Full secrets are returned only to upstream callers, never to UI views.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any

RESERVED_SLUGS = {"admin", "v1", "health"}
VALID_SLUG = re.compile(r"^[a-z0-9-]{1,32}$")
VALID_PROTOCOLS = {"responses", "messages", "chat"}


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )


def validate_slug(slug: str) -> str | None:
    if not isinstance(slug, str) or not VALID_SLUG.fullmatch(slug):
        return "Slug must match [a-z0-9-]{1,32}"
    if slug in RESERVED_SLUGS:
        return "Slug is reserved"
    return None


def mask_secret(secret: str) -> str:
    return secret[-4:] if isinstance(secret, str) else ""


def _masked_key(key: dict) -> dict:
    secret = key.get("secret")
    return {
        "id": key.get("id", ""),
        "label": key.get("label", ""),
        "last4": mask_secret(secret) if isinstance(secret, str) else "",
        "added_at": key.get("added_at", ""),
    }


class KeyStore:
    def __init__(self, path: str = "keys.json"):
        self.path = os.path.abspath(path)
        self._lock = threading.RLock()
        self._data: dict = {"groups": []}
        self._signature: tuple[int, int] | None = None
        self._round_robin: dict[str, int] = {}
        self._cooldowns: dict[str, float] = {}

    def _file_signature(self) -> tuple[int, int] | None:
        try:
            stat = os.stat(self.path)
            return stat.st_mtime_ns, stat.st_size
        except FileNotFoundError:
            return None
        except OSError:
            return None

    def _read_disk(self) -> dict:
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                value = json.load(handle)
        except (FileNotFoundError, json.JSONDecodeError, OSError, UnicodeDecodeError):
            return {"groups": []}
        if not isinstance(value, dict) or not isinstance(value.get("groups"), list):
            return {"groups": []}
        return value

    def _refresh_locked(self) -> dict:
        signature = self._file_signature()
        if signature != self._signature:
            self._data = self._read_disk()
            self._signature = signature
        return self._data

    def reload_if_changed(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._refresh_locked())

    def load(self) -> dict:
        return self.reload_if_changed()

    def save(self, data: dict) -> None:
        normalized = data if isinstance(data, dict) else {"groups": []}
        groups = normalized.get("groups")
        if not isinstance(groups, list):
            groups = []
        normalized = {"groups": groups}

        directory = os.path.dirname(self.path) or "."
        os.makedirs(directory, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".keys-", dir=directory)
        try:
            os.chmod(temporary, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(normalized, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
            os.chmod(self.path, 0o600)
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

        with self._lock:
            self._data = copy.deepcopy(normalized)
            self._signature = self._file_signature()

    def list_groups(self) -> list[dict]:
        with self._lock:
            data = self._refresh_locked()
            result = []
            for group in data["groups"]:
                if not isinstance(group, dict):
                    continue
                keys = group.get("keys")
                if not isinstance(keys, list):
                    keys = []
                masked_keys = []
                for key in keys:
                    if not isinstance(key, dict):
                        continue
                    masked = _masked_key(key)
                    remaining = self.cooldown_remaining(masked.get("id", ""))
                    if remaining > 0:
                        masked["cooldown_remaining_s"] = remaining
                    masked_keys.append(masked)
                result.append({
                    "slug": group.get("slug", ""),
                    "name": group.get("name", ""),
                    "protocol": group.get("protocol", "responses"),
                    "keys": masked_keys,
                })
            return result

    def _find_group_locked(self, slug: str) -> dict | None:
        data = self._refresh_locked()
        for group in data["groups"]:
            if isinstance(group, dict) and group.get("slug") == slug:
                return group
        return None

    def get_group(self, slug: str) -> dict | None:
        with self._lock:
            group = self._find_group_locked(slug)
            return copy.deepcopy(group) if group is not None else None

    def add_group(self, slug: str, name: str, protocol: str) -> dict:
        error = validate_slug(slug)
        if error:
            raise ValueError(error)
        if protocol not in VALID_PROTOCOLS:
            raise ValueError("Protocol must be responses, messages, or chat")
        with self._lock:
            data = self.load()
            for group in data["groups"]:
                if isinstance(group, dict) and group.get("slug") == slug:
                    raise ValueError("Group slug already exists")
            group = {
                "slug": slug,
                "name": name if isinstance(name, str) else str(name),
                "protocol": protocol,
                "keys": [],
            }
            data["groups"].append(group)
            self.save(data)
            return copy.deepcopy(group)

    def add_key(
        self,
        slug: str,
        secret: str,
        label: str = "",
        protocol: str | None = None,
    ) -> dict:
        if not isinstance(secret, str) or not secret:
            raise ValueError("Secret is required")
        with self._lock:
            data = self.load()
            for group in data["groups"]:
                if not isinstance(group, dict) or group.get("slug") != slug:
                    continue
                key = {
                    "id": "k" + uuid.uuid4().hex,
                    "secret": secret,
                    "label": label if isinstance(label, str) else "",
                    "added_at": utc_timestamp(),
                }
                keys = group.setdefault("keys", [])
                if not isinstance(keys, list):
                    keys = []
                    group["keys"] = keys
                if not keys and protocol in VALID_PROTOCOLS:
                    group["protocol"] = protocol
                keys.append(key)
                self.save(data)
                return copy.deepcopy(key)
            raise KeyError("Group not found")

    def remove_key(self, slug: str, key_id: str) -> bool:
        with self._lock:
            data = self.load()
            for group in data["groups"]:
                if not isinstance(group, dict) or group.get("slug") != slug:
                    continue
                keys = group.get("keys", [])
                if not isinstance(keys, list):
                    return False
                filtered = [
                    key for key in keys
                    if not (isinstance(key, dict) and key.get("id") == key_id)
                ]
                if len(filtered) == len(keys):
                    return False
                group["keys"] = filtered
                self.save(data)
                self._cooldowns.pop(key_id, None)
                return True
            return False

    def remove_group(self, slug: str) -> bool:
        with self._lock:
            data = self.load()
            groups = data["groups"]
            removed_ids = []
            for group in groups:
                if not isinstance(group, dict) or group.get("slug") != slug:
                    continue
                keys = group.get("keys")
                if not isinstance(keys, list):
                    continue
                removed_ids.extend(
                    key.get("id")
                    for key in keys
                    if isinstance(key, dict) and isinstance(key.get("id"), str)
                )
            filtered = [
                group for group in groups
                if not (isinstance(group, dict) and group.get("slug") == slug)
            ]
            if len(filtered) == len(groups):
                return False
            data["groups"] = filtered
            self.save(data)
            self._round_robin.pop(slug, None)
            for key_id in removed_ids:
                self._cooldowns.pop(key_id, None)
            return True

    def mark_key_failed(self, key_id: str, cooldown_seconds: float) -> None:
        if not key_id or cooldown_seconds <= 0:
            return
        until = time.monotonic() + cooldown_seconds
        with self._lock:
            previous = self._cooldowns.get(key_id, 0.0)
            if until > previous:
                self._cooldowns[key_id] = until

    def mark_key_healthy(self, key_id: str) -> None:
        if not key_id:
            return
        with self._lock:
            self._cooldowns.pop(key_id, None)

    def cooldown_remaining(self, key_id: str) -> int:
        if not key_id:
            return 0
        now = time.monotonic()
        with self._lock:
            until = self._cooldowns.get(key_id)
            if until is None:
                return 0
            remaining = until - now
            if remaining <= 0:
                self._cooldowns.pop(key_id, None)
                return 0
            return math.ceil(remaining)

    def _select_candidates_locked(self, slug: str, group: dict) -> list[dict]:
        keys = group.get("keys")
        if not isinstance(keys, list) or not keys:
            return []
        usable = [
            key
            for key in keys
            if isinstance(key, dict)
            and isinstance(key.get("secret"), str)
            and key.get("secret")
        ]
        if not usable:
            return []
        start = self._round_robin.get(slug, 0) % len(usable)
        self._round_robin[slug] = start + 1
        rotated = usable[start:] + usable[:start]

        now = time.monotonic()
        healthy = []
        cooling = []
        for key in rotated:
            key_id = key.get("id", "")
            until = self._cooldowns.get(key_id) if isinstance(key_id, str) else None
            if until is not None and until > now:
                cooling.append((until, key))
            else:
                if until is not None and isinstance(key_id, str):
                    self._cooldowns.pop(key_id, None)
                healthy.append(key)
        cooling.sort(key=lambda pair: pair[0])
        ordered = healthy + [pair[1] for pair in cooling]
        return [dict(key) for key in ordered]

    def resolve_group_for_request(self, slug: str) -> tuple[str | None, list[dict]]:
        with self._lock:
            group = self._find_group_locked(slug)
            if group is None:
                return None, []
            protocol = group.get("protocol", "responses")
            proto_str = protocol if isinstance(protocol, str) else ""
            return proto_str, self._select_candidates_locked(slug, group)

    def select_candidates(self, slug: str) -> list[dict]:
        with self._lock:
            group = self._find_group_locked(slug)
            if not group:
                return []
            return self._select_candidates_locked(slug, group)

    def select_key(self, slug: str) -> dict | None:
        candidates = self.select_candidates(slug)
        return candidates[0] if candidates else None


def load_keys(path: str = "keys.json") -> dict:
    return KeyStore(path).load()


def save_keys(path: str, data: dict) -> None:
    KeyStore(path).save(data)
