"""Thread-safe inbound rate limiting, concurrency cap, and upstream 429 circuit breaker.

Pure stdlib module with no network or disk I/O. Keys circuit state by a short
SHA-256 fingerprint of the upstream secret so raw secrets are never stored here.
"""

from __future__ import annotations

import hashlib
import math
import threading
import time

_SUSPENSION_MARKERS = (
    "已暂停调度",
    "缓存命中率",
    "account suspended",
    "scheduling suspended",
)
_SUSPENSION_MIN_COOLDOWN = 120.0
_MAX_BUCKETS = 1024


def is_account_suspension_message(message: str) -> bool:
    """Detect upstream 429 messages indicating account-level scheduling suspension."""
    if not isinstance(message, str) or not message:
        return False
    lowered = message.lower()
    return any(marker in lowered for marker in _SUSPENSION_MARKERS)


def key_fingerprint(secret: str) -> str:
    """Return a non-reversible short fingerprint for an upstream API secret."""
    if not isinstance(secret, str) or not secret:
        return ""
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()[:16]


class RateLimiter:
    """Coordinates inbound token-bucket RPM, max in-flight requests, and 429 circuit breaker."""

    def __init__(
        self,
        rpm: int = 0,
        burst: int = 0,
        max_concurrent: int = 0,
        upstream_429_cooldown: float = 30.0,
        clock=time.monotonic,
    ):
        self.rpm = max(0, int(rpm))
        if burst > 0:
            self.burst = int(burst)
        elif self.rpm > 0:
            self.burst = max(1, min(self.rpm, max(5, self.rpm // 3)))
        else:
            self.burst = 0
        self.max_concurrent = max(0, int(max_concurrent))
        self.upstream_429_cooldown = max(0.0, float(upstream_429_cooldown))
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}
        self._in_flight = 0
        self._circuits: dict[str, tuple[float, str]] = {}

    @classmethod
    def from_config(cls, config) -> "RateLimiter":
        return cls(
            rpm=getattr(config, "rate_limit_rpm", 0),
            burst=getattr(config, "rate_limit_burst", 0),
            max_concurrent=getattr(config, "max_concurrent", 0),
            upstream_429_cooldown=getattr(config, "upstream_429_cooldown", 30.0),
        )

    def _evict_buckets_locked(self, now: float, rate: float, capacity: float) -> None:
        if len(self._buckets) < _MAX_BUCKETS:
            return
        stale = [
            key
            for key, (tokens, last_ts) in self._buckets.items()
            if tokens + max(0.0, now - last_ts) * rate >= capacity
        ]
        for key in stale:
            self._buckets.pop(key, None)
        if len(self._buckets) >= _MAX_BUCKETS:
            oldest = min(self._buckets, key=lambda k: self._buckets[k][1])
            self._buckets.pop(oldest, None)

    def check_rpm(self, bucket_key: str) -> int:
        """Consume one token for bucket_key. Return 0 if allowed, else Retry-After seconds."""
        if self.rpm <= 0:
            return 0
        rate = self.rpm / 60.0
        capacity = float(max(1, self.burst))
        now = self._clock()
        with self._lock:
            entry = self._buckets.get(bucket_key)
            if entry is None:
                self._evict_buckets_locked(now, rate, capacity)
                tokens = capacity
            else:
                prev_tokens, last_ts = entry
                elapsed = max(0.0, now - last_ts)
                tokens = min(capacity, prev_tokens + elapsed * rate)
            if tokens >= 1.0:
                self._buckets[bucket_key] = (tokens - 1.0, now)
                return 0
            self._buckets[bucket_key] = (tokens, now)
            wait_seconds = (1.0 - tokens) / rate
            return max(1, math.ceil(wait_seconds))

    def acquire_slot(self) -> bool:
        """Acquire one in-flight inference slot without blocking."""
        if self.max_concurrent <= 0:
            return True
        with self._lock:
            if self._in_flight >= self.max_concurrent:
                return False
            self._in_flight += 1
            return True

    def release_slot(self) -> None:
        """Release a previously acquired in-flight slot."""
        if self.max_concurrent <= 0:
            return
        with self._lock:
            if self._in_flight > 0:
                self._in_flight -= 1

    def circuit_status(self, secret: str) -> tuple[int, str]:
        """Return (remaining_seconds, reason) if the circuit is open for this key."""
        if self.upstream_429_cooldown <= 0 or not secret:
            return 0, ""
        fp = key_fingerprint(secret)
        now = self._clock()
        with self._lock:
            entry = self._circuits.get(fp)
            if entry is None:
                return 0, ""
            remaining = entry[0] - now
            if remaining <= 0:
                self._circuits.pop(fp, None)
                return 0, ""
            return math.ceil(remaining), entry[1]

    def record_upstream_429(self, secret: str, message: str = "") -> float:
        """Open or extend the upstream 429 circuit for this key and return cooldown seconds."""
        if self.upstream_429_cooldown <= 0 or not secret:
            return 0.0
        cooldown = self.upstream_429_cooldown
        if is_account_suspension_message(message):
            cooldown = max(cooldown, _SUSPENSION_MIN_COOLDOWN)
        fp = key_fingerprint(secret)
        until = self._clock() + cooldown
        short_msg = (message or "Upstream rate limited")[:300]
        with self._lock:
            prev = self._circuits.get(fp)
            if prev is None or until > prev[0]:
                self._circuits[fp] = (until, short_msg)
        return cooldown

    def record_upstream_ok(self, secret: str) -> None:
        """Clear any open circuit for this key after a healthy upstream response."""
        fp = key_fingerprint(secret)
        if not fp:
            return
        with self._lock:
            self._circuits.pop(fp, None)

    def reset_circuit(self, secret: str) -> None:
        """Manually clear the circuit breaker for a key (used by admin reset)."""
        self.record_upstream_ok(secret)
