"""Single module responsible for upstream network I/O.

Builds upstream HTTP/HTTPS requests over a keep-alive pool and converts
HTTP/network failures into structured UpstreamFailure exceptions.
"""

from __future__ import annotations

import http.client
import json
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from .config import (
    DEFAULT_OPENAI_BETA,
    DEFAULT_ORIGINATOR,
    GatewayConfig,
    _is_valid_header_value,
    _normalize_header_value,
    _normalize_optional_header,
    _normalize_user_agent,
)

_NETWORK_ERRORS = (
    urllib.error.URLError,
    TimeoutError,
    socket.timeout,
    ConnectionError,
    http.client.HTTPException,
    OSError,
)

_REUSE_ERRORS = (
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
    BrokenPipeError,
    ConnectionResetError,
)

_SSL_CONTEXT = ssl.create_default_context()

_MAX_SSE_LINE_BYTES = 4 * 1024 * 1024
_MAX_SSE_EVENT_BYTES = 16 * 1024 * 1024


@dataclass
class UpstreamFailure(Exception):
    status: int
    code: object
    message: str
    error_type: str = "upstream_error"
    retry_after: int | None = None


class UpstreamStreamError(Exception):
    """Network or timeout failure while reading an upstream SSE stream."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail


def upstream_headers(
    config: GatewayConfig,
    api_key: str | None = None,
    session_id: str | None = None,
    body: bytes | dict | None = None,
) -> dict:
    secret = config.api_key if api_key is None else api_key
    accept = "application/json"
    if isinstance(body, dict):
        if body.get("stream") is True:
            accept = "text/event-stream"
    elif isinstance(body, bytes):
        try:
            payload = json.loads(body.decode("utf-8"))
            if isinstance(payload, dict) and payload.get("stream") is True:
                accept = "text/event-stream"
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
            pass

    headers = {
        "Authorization": f"Bearer {secret}",
        "Content-Type": "application/json",
        "Accept": accept,
        "User-Agent": _normalize_user_agent(getattr(config, "user_agent", None)),
        "originator": _normalize_header_value(
            getattr(config, "originator", DEFAULT_ORIGINATOR), DEFAULT_ORIGINATOR
        ),
    }
    openai_beta = _normalize_optional_header(
        getattr(config, "openai_beta", DEFAULT_OPENAI_BETA), DEFAULT_OPENAI_BETA
    )
    if openai_beta:
        headers["OpenAI-Beta"] = openai_beta
    if isinstance(session_id, str):
        normalized_session_id = session_id.strip()
        if normalized_session_id and _is_valid_header_value(normalized_session_id):
            headers["session_id"] = normalized_session_id
    return headers


def upstream_url(config: GatewayConfig, path: str) -> str:
    return f"{config.base_url}{path}"


def _enable_tcp_nodelay(sock) -> None:
    if sock is None:
        return
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass


class _PooledHTTPConnection(http.client.HTTPConnection):
    def connect(self) -> None:
        super().connect()
        _enable_tcp_nodelay(self.sock)


class _PooledHTTPSConnection(http.client.HTTPSConnection):
    def connect(self) -> None:
        super().connect()
        _enable_tcp_nodelay(self.sock)


class _PooledResponse:
    """Wrapper around http.client responses that returns drained connections to the pool."""

    def __init__(self, conn, resp, pool: "_UpstreamPool", key: tuple):
        self._conn = conn
        self._resp = resp
        self._pool = pool
        self._key = key
        self._closed = False
        self.status = resp.status
        self.headers = resp.headers

    def read(self, amt=None) -> bytes:
        return self._resp.read() if amt is None else self._resp.read(amt)

    def readline(self, limit: int = -1) -> bytes:
        return self._resp.readline() if limit < 0 else self._resp.readline(limit)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        was_drained = False
        will_close = True
        try:
            was_drained = self._resp.isclosed()
            will_close = getattr(self._resp, "will_close", True)
        except Exception:
            was_drained = False
        try:
            self._resp.close()
        except Exception:
            pass
        if was_drained and not will_close:
            self._pool.release(self._key, self._conn)
            return
        try:
            self._conn.close()
        except Exception:
            pass


class _UpstreamPool:
    """Pool koneksi HTTP/HTTPS thread-safe berbasis Python stdlib."""

    def __init__(self, max_idle: int = 16, idle_ttl: float = 60.0):
        self.max_idle = max_idle
        self.idle_ttl = idle_ttl
        self._lock = threading.Lock()
        self._idle: dict[tuple[str, str, int], list[tuple[object, float]]] = {}

    def _new_conn(self, scheme: str, host: str, port: int, timeout: float):
        if scheme == "https":
            return _PooledHTTPSConnection(
                host, port=port, timeout=timeout, context=_SSL_CONTEXT
            )
        return _PooledHTTPConnection(host, port=port, timeout=timeout)

    def acquire(
        self, scheme: str, host: str, port: int, timeout: float
    ) -> tuple[object, bool]:
        key = (scheme, host, port)
        now = time.monotonic()
        stale = []
        chosen = None
        with self._lock:
            bucket = self._idle.get(key)
            while bucket:
                conn, last_used = bucket.pop()
                if now - last_used <= self.idle_ttl and getattr(conn, "sock", None) is not None:
                    chosen = conn
                    break
                stale.append(conn)
        for conn in stale:
            try:
                conn.close()
            except Exception:
                pass
        if chosen is not None:
            chosen.timeout = timeout
            if chosen.sock is not None:
                chosen.sock.settimeout(timeout)
            return chosen, True
        return self._new_conn(scheme, host, port, timeout), False

    def release(self, key: tuple[str, str, int], conn) -> None:
        now = time.monotonic()
        evicted = None
        with self._lock:
            bucket = self._idle.setdefault(key, [])
            if len(bucket) >= self.max_idle:
                evicted, _ = bucket.pop(0)
            bucket.append((conn, now))
        if evicted is not None:
            try:
                evicted.close()
            except Exception:
                pass


_POOL = _UpstreamPool()


import functools
import os

_PROXY_ENV_KEYS = (
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
    "NO_PROXY",
    "no_proxy",
)


@functools.lru_cache(maxsize=32)
def _cached_uses_proxy(scheme: str, host: str, env_snapshot: tuple[str, ...]) -> bool:
    proxies = urllib.request.getproxies()
    if scheme not in proxies:
        return False
    return not urllib.request.proxy_bypass(host)


@functools.lru_cache(maxsize=32)
def _split_url(url: str) -> tuple[str, str, int, str]:
    parts = urllib.parse.urlsplit(url)
    scheme = (parts.scheme or "https").lower()
    host = parts.hostname or ""
    port = parts.port or (443 if scheme == "https" else 80)
    target = parts.path or "/"
    if parts.query:
        target = f"{target}?{parts.query}"
    return scheme, host, port, target


def _uses_proxy(scheme: str, host: str) -> bool:
    if host.lower() in ("127.0.0.1", "localhost", "::1"):
        return False
    env_snapshot = tuple(os.environ.get(key, "") for key in _PROXY_ENV_KEYS)
    return _cached_uses_proxy(scheme, host, env_snapshot)


def open_upstream(
    config: GatewayConfig,
    method: str,
    path: str,
    body: bytes | None = None,
    api_key: str | None = None,
    session_id: str | None = None,
):
    url = upstream_url(config, path)
    scheme, host, port, target = _split_url(url)
    headers = upstream_headers(config, api_key, session_id=session_id, body=body)

    if _uses_proxy(scheme, host) or scheme not in ("http", "https"):
        request = urllib.request.Request(
            url, data=body, headers=headers, method=method
        )
        return urllib.request.urlopen(request, timeout=config.upstream_timeout)
    req_headers = dict(headers)
    req_headers["Connection"] = "keep-alive"
    key = (scheme, host, port)

    for attempt in range(2):
        conn, reused = _POOL.acquire(scheme, host, port, config.upstream_timeout)
        try:
            conn.request(method, target, body=body, headers=req_headers)
            resp = conn.getresponse()
            return _PooledResponse(conn, resp, _POOL, key)
        except _REUSE_ERRORS:
            try:
                conn.close()
            except Exception:
                pass
            if reused and attempt == 0:
                continue
            raise
        except Exception:
            try:
                conn.close()
            except Exception:
                pass
            raise


def _read_http_error(exc: urllib.error.HTTPError) -> bytes:
    try:
        return exc.read(2_000_000)
    except (OSError, http.client.IncompleteRead):
        return b""
    finally:
        exc.close()


def parse_error_body(body: bytes) -> tuple[str, str | None]:
    raw = body.decode("utf-8", "replace")
    message = ""
    code = None

    parsed = None
    if raw:
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            parsed = None

    if isinstance(parsed, dict):
        nested_error = parsed.get("error")
        if isinstance(nested_error, dict):
            message_value = nested_error.get("message")
            code_value = nested_error.get("code")
            if isinstance(message_value, str):
                message = message_value
            if isinstance(code_value, str):
                code = code_value
        if not message:
            for key in ("message", "detail"):
                value = parsed.get(key)
                if isinstance(value, str):
                    message = value
                    break
                if isinstance(value, dict):
                    nested_message = value.get("message")
                    if isinstance(nested_message, str):
                        message = nested_message
                        break
        if code is None:
            code_value = parsed.get("code")
            if isinstance(code_value, str):
                code = code_value

    if not message:
        message = raw.strip() if raw.strip() else "Upstream request failed"
    message = message[:500]

    return message, code


def request_upstream(
    config: GatewayConfig,
    method: str,
    path: str,
    body: bytes | None = None,
    api_key: str | None = None,
    session_id: str | None = None,
):
    """Open an upstream response, converting HTTP/network errors into UpstreamFailure."""
    try:
        response = open_upstream(
            config, method, path, body, api_key, session_id=session_id
        )
    except urllib.error.HTTPError as exc:
        message, code = parse_error_body(_read_http_error(exc))
        raise UpstreamFailure(exc.code, code, message) from None
    except _NETWORK_ERRORS as exc:
        raise UpstreamFailure(
            502,
            "upstream_unreachable",
            "Upstream unreachable",
            error_type="upstream_unreachable",
        ) from exc

    if response.status >= 400:
        try:
            error_body = response.read(2_000_000)
        except (OSError, http.client.IncompleteRead):
            error_body = b""
        finally:
            response.close()
        message, code = parse_error_body(error_body)
        raise UpstreamFailure(response.status, code, message)
    return response


def _classify_stream_error(exc: Exception) -> UpstreamStreamError:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return UpstreamStreamError("upstream_timeout", str(exc) or "read timed out")
    if isinstance(exc, http.client.IncompleteRead):
        return UpstreamStreamError("upstream_incomplete_read", str(exc))
    if isinstance(exc, (ConnectionResetError, BrokenPipeError, http.client.RemoteDisconnected)):
        return UpstreamStreamError("upstream_reset", str(exc))
    return UpstreamStreamError("upstream_read_error", str(exc))


def read_stream_response(response):
    """Yield (event_name, data) pairs from an upstream SSE response."""
    event_name = ""
    data_lines: list[bytes] = []
    event_bytes = 0

    while True:
        try:
            line = response.readline(_MAX_SSE_LINE_BYTES + 1)
        except (http.client.IncompleteRead, http.client.HTTPException, TimeoutError, socket.timeout, OSError) as exc:
            raise _classify_stream_error(exc) from exc
        if not line:
            break
        if len(line) > _MAX_SSE_LINE_BYTES:
            raise UpstreamStreamError(
                "sse_line_too_large",
                f"SSE line exceeds {_MAX_SSE_LINE_BYTES} bytes",
            )
        line = line.rstrip(b"\r\n")
        if not line:
            if data_lines:
                try:
                    data = b"\n".join(data_lines).decode("utf-8", "replace")
                except Exception:
                    data = ""
                yield event_name, data
            event_name = ""
            data_lines = []
            event_bytes = 0
            continue
        if line.startswith(b":"):
            continue
        event_bytes += len(line)
        if event_bytes > _MAX_SSE_EVENT_BYTES:
            raise UpstreamStreamError(
                "sse_event_too_large",
                f"SSE event exceeds {_MAX_SSE_EVENT_BYTES} bytes",
            )
        if line.startswith(b"event:"):
            event_name = line[len(b"event:"):].strip().decode(
                "utf-8", "replace"
            )
        elif line.startswith(b"data:"):
            data_lines.append(line[len(b"data:"):].strip())

    if data_lines:
        data = b"\n".join(data_lines).decode("utf-8", "replace")
        yield event_name, data
