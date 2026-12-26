"""Client I/O mixin for GatewayHandler.

Writes raw/JSON/SSE responses to clients and reads inbound request bodies.
Does not route requests, call upstream, or enforce gateway auth.
"""

from __future__ import annotations

import http.client
import json

from .translate import strip_instructions
from .upstream import UpstreamFailure

_CLIENT_GONE = (BrokenPipeError, ConnectionResetError, OSError)
_DEFAULT_MAX_BODY = 16 * 1024 * 1024


class RequestBodyTooLarge(Exception):
    """Raised when an inbound request body exceeds the configured limit."""


def close_quietly(response) -> None:
    try:
        response.close()
    except Exception:
        pass


def sanitize_json_body(body: bytes, content_type: str) -> bytes:
    """Strip instructions from JSON response bodies; pass non-JSON through unchanged."""
    if "application/json" not in content_type.lower():
        return body
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return body
    return json.dumps(
        strip_instructions(parsed),
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


class HandlerIO:
    """Handler mixin that communicates solely with the client socket."""

    def write_bytes(self, body: bytes) -> bool:
        try:
            self.wfile.write(body)
            return True
        except _CLIENT_GONE:
            return False

    def send_json(self, status: int, payload: dict, headers=None) -> None:
        body = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if headers:
            for name, value in headers.items():
                self.send_header(name, str(value))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if getattr(self, "command", "") != "HEAD":
            self.write_bytes(body)

    def send_error_body(
        self,
        status: int,
        error_type: str,
        code,
        message: str,
        extra_headers: dict | None = None,
    ) -> None:
        self.close_connection = True
        error: dict = {"message": message, "type": error_type}
        if code is not None:
            error["code"] = code
        headers = {"Connection": "close"}
        if extra_headers:
            headers.update(extra_headers)
        self.send_json(status, {"error": error}, headers=headers)

    def send_rate_limited(
        self,
        retry_after: int,
        message: str = "Too many requests",
        code: str = "rate_limit_exceeded",
    ) -> None:
        wait = max(1, int(retry_after))
        self.send_error_body(
            429,
            "rate_limit_error",
            code,
            message,
            extra_headers={"Retry-After": str(wait)},
        )

    def send_unauthorized(self) -> None:
        self.send_error_body(401, "unauthorized", "unauthorized", "Unauthorized")

    def send_invalid_json(self) -> None:
        self.send_error_body(400, "invalid_json", "invalid_json", "Invalid JSON")

    def send_payload_too_large(self) -> None:
        self.send_error_body(
            413,
            "payload_too_large",
            "payload_too_large",
            "Request body too large",
        )

    def send_not_found(self) -> None:
        self.send_error_body(404, "not_found", "not_found", "Not Found")

    def send_network_error(self) -> None:
        self.send_failure(
            UpstreamFailure(502, "upstream_unreachable", "Upstream unreachable",
                            error_type="upstream_unreachable")
        )

    def send_failure(self, failure: UpstreamFailure) -> None:
        extra = (
            {"Retry-After": str(max(1, int(failure.retry_after)))}
            if failure.retry_after is not None
            else None
        )
        self.send_error_body(
            failure.status,
            failure.error_type,
            failure.code if failure.code not in (None, "") else None,
            failure.message,
            extra_headers=extra,
        )

    def _max_request_body(self) -> int:
        config = getattr(self, "config", None)
        limit = getattr(config, "max_request_body", _DEFAULT_MAX_BODY)
        return limit if isinstance(limit, int) and limit > 0 else _DEFAULT_MAX_BODY

    def _read_chunked_body(self, limit: int) -> bytes:
        chunks: list[bytes] = []
        total = 0
        while True:
            try:
                size_line = self.rfile.readline(65536)
            except (OSError, http.client.IncompleteRead):
                return b"".join(chunks)
            if not size_line:
                break
            size_text = size_line.split(b";", 1)[0].strip()
            try:
                size = int(size_text, 16)
            except ValueError:
                return b""
            if size < 0:
                return b""
            if size == 0:
                trailer_bytes = 0
                trailer_lines = 0
                while True:
                    try:
                        trailer = self.rfile.readline(65536)
                    except (OSError, http.client.IncompleteRead):
                        break
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                    trailer_bytes += len(trailer)
                    trailer_lines += 1
                    if (
                        total + trailer_bytes > limit
                        or trailer_bytes > 65536
                        or trailer_lines > 64
                    ):
                        raise RequestBodyTooLarge()
                break
            total += size
            if total > limit:
                raise RequestBodyTooLarge()
            try:
                data = self.rfile.read(size)
                self.rfile.readline(4)
            except (OSError, http.client.IncompleteRead):
                return b"".join(chunks)
            chunks.append(data)
        return b"".join(chunks)

    def read_request_body(self) -> bytes:
        limit = self._max_request_body()
        transfer_encoding = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in transfer_encoding:
            return self._read_chunked_body(limit)
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return b""
        if length <= 0:
            return b""
        if length > limit:
            raise RequestBodyTooLarge()
        try:
            return self.rfile.read(length)
        except (OSError, http.client.IncompleteRead):
            return b""

    def parse_json_body(self, body: bytes) -> tuple[dict | None, bool]:
        try:
            value = json.loads(body.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
            return None, False
        return (value, True) if isinstance(value, dict) else (None, False)

    def send_raw(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if getattr(self, "command", "") != "HEAD":
            self.write_bytes(body)

    def flush_client(self) -> bool:
        try:
            self.wfile.flush()
            return True
        except _CLIENT_GONE:
            return False

    def write_sse_json(self, payload: dict) -> bool:
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if not self.write_bytes(f"data: {data}\n\n".encode("utf-8")):
            return False
        return self.flush_client()

    def write_done(self) -> bool:
        if not self.write_bytes(b"data: [DONE]\n\n"):
            return False
        return self.flush_client()

    def start_sse(self, status: int = 200, content_type: str = "text/event-stream"):
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
