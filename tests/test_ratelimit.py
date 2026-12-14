"""Unit and integration tests for rate limiting, concurrency caps, and 429 circuit breaker."""

from __future__ import annotations

import http.client
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tests.helpers import UPSTREAM_KEY
from xingchi_gateway.config import create_config
from xingchi_gateway.ratelimit import (
    RateLimiter,
    is_account_suspension_message,
    key_fingerprint,
)
from xingchi_gateway.server import create_server


class _FakeClock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _start_gateway(**config_kwargs):
    tmp = tempfile.TemporaryDirectory()
    config = create_config(
        api_key=config_kwargs.pop("api_key", UPSTREAM_KEY),
        keys_file=os.path.join(tmp.name, "keys.json"),
        stats_file="off",
        **config_kwargs,
    )
    server = create_server(config, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return tmp, server, thread


def _request(port: int, method: str, path: str, body: dict | None = None, headers: dict | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    req_headers = dict(headers or {})
    raw = b""
    if body is not None:
        raw = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
        req_headers["Content-Length"] = str(len(raw))
    conn.request(method, path, body=raw if body is not None else None, headers=req_headers)
    resp = conn.getresponse()
    data = resp.read()
    hdrs = {k.lower(): v for k, v in resp.getheaders()}
    status = resp.status
    conn.close()
    return status, hdrs, json.loads(data.decode("utf-8")) if data else {}


class RateLimiterUnitTests(unittest.TestCase):
    def test_82_token_bucket_burst_and_refill(self):
        clock = _FakeClock()
        limiter = RateLimiter(rpm=60, burst=2, clock=clock)
        self.assertEqual(limiter.check_rpm("default:127.0.0.1"), 0)
        self.assertEqual(limiter.check_rpm("default:127.0.0.1"), 0)
        wait = limiter.check_rpm("default:127.0.0.1")
        self.assertEqual(wait, 1)
        # Separate bucket key stays unaffected
        self.assertEqual(limiter.check_rpm("other:127.0.0.1"), 0)
        # Advancing 1s refills 1 token at 60 RPM
        clock.advance(1.0)
        self.assertEqual(limiter.check_rpm("default:127.0.0.1"), 0)

    def test_83_concurrency_acquire_and_release(self):
        limiter = RateLimiter(max_concurrent=2)
        self.assertTrue(limiter.acquire_slot())
        self.assertTrue(limiter.acquire_slot())
        self.assertFalse(limiter.acquire_slot())
        limiter.release_slot()
        self.assertTrue(limiter.acquire_slot())
        limiter.release_slot()
        limiter.release_slot()

    def test_84_circuit_breaker_normal_and_suspension_escalation(self):
        clock = _FakeClock()
        limiter = RateLimiter(upstream_429_cooldown=30.0, clock=clock)
        secret = "sk-test-secret-1"
        self.assertEqual(limiter.circuit_status(secret), (0, ""))

        cd = limiter.record_upstream_429(secret, "Rate limit reached")
        self.assertEqual(cd, 30.0)
        rem, reason = limiter.circuit_status(secret)
        self.assertEqual(rem, 30)
        self.assertIn("Rate limit", reason)

        # Suspension message escalates cooldown to at least 120s
        self.assertTrue(is_account_suspension_message("当前账号近期 GPT 缓存命中率过低，已暂停调度"))
        cd2 = limiter.record_upstream_429(secret, "当前账号近期 GPT 缓存命中率过低，已暂停调度")
        self.assertGreaterEqual(cd2, 120.0)
        rem2, _ = limiter.circuit_status(secret)
        self.assertGreaterEqual(rem2, 120)

        # Expiry clears circuit
        clock.advance(121.0)
        self.assertEqual(limiter.circuit_status(secret), (0, ""))

        # Fingerprint does not expose raw secret
        fp = key_fingerprint(secret)
        self.assertEqual(len(fp), 16)
        self.assertNotIn("secret", fp)

    def test_85_config_validation_for_rate_limit_fields(self):
        cfg = create_config(
            api_key=UPSTREAM_KEY,
            rate_limit_rpm=30,
            rate_limit_burst=10,
            max_concurrent=4,
            upstream_429_cooldown=45.0,
        )
        self.assertEqual(cfg.rate_limit_rpm, 30)
        self.assertEqual(cfg.rate_limit_burst, 10)
        self.assertEqual(cfg.max_concurrent, 4)
        self.assertEqual(cfg.upstream_429_cooldown, 45.0)
        with self.assertRaises(ValueError):
            create_config(api_key=UPSTREAM_KEY, rate_limit_rpm=-1)
        with self.assertRaises(ValueError):
            create_config(api_key=UPSTREAM_KEY, max_concurrent=-1)
        with self.assertRaises(ValueError):
            create_config(api_key=UPSTREAM_KEY, upstream_429_cooldown=-5.0)


class RateLimitIntegrationTests(unittest.TestCase):
    def test_86_inbound_rpm_and_concurrency_cap_with_retry_after(self):
        release_event = threading.Event()
        entered_event = threading.Event()
        calls = {"count": 0}

        class SlowUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, fmt, *args):
                return
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                calls["count"] += 1
                if self.server.block_first and calls["count"] == 1:
                    entered_event.set()
                    release_event.wait(timeout=5.0)
                body = json.dumps({
                    "id": "resp_ok",
                    "object": "response",
                    "created_at": 1700000000,
                    "model": "gpt-6.1-sol",
                    "status": "completed",
                    "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}],
                    "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), SlowUpstream)
        upstream.block_first = True
        upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        upstream_thread.start()
        base_url = f"http://127.0.0.1:{upstream.server_address[1]}"
        tmp, server, _ = _start_gateway(
            base_url=base_url,
            rate_limit_rpm=60,
            rate_limit_burst=2,
            max_concurrent=1,
            upstream_429_cooldown=0.0,
        )
        port = server.server_address[1]
        payload = {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "hi"}]}
        try:
            first_result = {}
            def run_first():
                first_result["res"] = _request(port, "POST", "/v1/chat/completions", payload)

            t1 = threading.Thread(target=run_first)
            t1.start()
            self.assertTrue(entered_event.wait(timeout=3.0))

            # Second concurrent request is rejected immediately with 429 concurrency limit
            st2, hdrs2, body2 = _request(port, "POST", "/v1/chat/completions", payload)
            self.assertEqual(st2, 429)
            self.assertEqual(body2["error"]["code"], "concurrency_limit_exceeded")
            self.assertIn("retry-after", hdrs2)

            # Health endpoint remains exempt
            st_h, _, body_h = _request(port, "GET", "/healthz")
            self.assertEqual(st_h, 200)
            self.assertEqual(body_h["status"], "ok")

            release_event.set()
            t1.join(timeout=5.0)
            self.assertEqual(first_result["res"][0], 200)

            # Burst=2 tokens were consumed by request 1 & 2, so request 3 hits RPM limit
            st3, hdrs3, body3 = _request(port, "POST", "/v1/chat/completions", payload)
            self.assertEqual(st3, 429)
            self.assertEqual(body3["error"]["code"], "rate_limit_exceeded")
            self.assertGreaterEqual(int(hdrs3.get("retry-after", "0")), 1)
            self.assertEqual(calls["count"], 1)
        finally:
            release_event.set()
            server.shutdown()
            server.server_close()
            upstream.shutdown()
            upstream.server_close()
            tmp.cleanup()

    def test_87_single_env_key_429_opens_circuit_and_fast_fails_locally(self):
        calls = {"count": 0}

        class RateLimitUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, fmt, *args):
                return
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                calls["count"] += 1
                body = json.dumps({
                    "error": {
                        "message": "当前账号近期 GPT 缓存命中率过低（低于 55%），已暂停调度",
                        "code": "rate_limit",
                    }
                }, ensure_ascii=False).encode("utf-8")
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), RateLimitUpstream)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        base_url = f"http://127.0.0.1:{upstream.server_address[1]}"
        tmp, server, _ = _start_gateway(
            base_url=base_url,
            upstream_429_cooldown=30.0,
        )
        port = server.server_address[1]
        payload = {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "hi"}]}
        try:
            st1, hdrs1, _ = _request(port, "POST", "/v1/chat/completions", payload)
            self.assertEqual(st1, 429)
            self.assertGreaterEqual(int(hdrs1.get("retry-after", "0")), 120)
            self.assertEqual(calls["count"], 1)

            # Second request fast-fails locally without contacting upstream
            st2, hdrs2, body2 = _request(port, "POST", "/v1/chat/completions", payload)
            self.assertEqual(st2, 429)
            self.assertEqual(body2["error"]["code"], "upstream_cooldown")
            self.assertGreaterEqual(int(hdrs2.get("retry-after", "0")), 100)
            self.assertEqual(calls["count"], 1)
        finally:
            server.shutdown()
            server.server_close()
            upstream.shutdown()
            upstream.server_close()
            tmp.cleanup()

    def test_88_admin_reset_cooldown_also_clears_circuit_breaker(self):
        calls = {"count": 0}

        class ToggleUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, fmt, *args):
                return
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                calls["count"] += 1
                if self.server.fail_429:
                    body = b'{"error":{"message":"too many requests","code":"rate_limit"}}'
                    status = 429
                else:
                    body = json.dumps({
                        "id": "resp_ok",
                        "object": "response",
                        "created_at": 1700000000,
                        "model": "gpt-6.1-sol",
                        "status": "completed",
                        "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "back"}]}],
                        "usage": {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5},
                    }).encode("utf-8")
                    status = 200
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), ToggleUpstream)
        upstream.fail_429 = True
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        base_url = f"http://127.0.0.1:{upstream.server_address[1]}"
        tmp, server, _ = _start_gateway(
            base_url=base_url,
            admin_token="admin-secret-token",
            upstream_429_cooldown=60.0,
        )
        server.keystore.add_group("g1", "Group 1", "responses")
        key = server.keystore.add_key("g1", "sk-group-only-key", "primary")
        port = server.server_address[1]
        payload = {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "hi"}]}
        try:
            st1, _, _ = _request(port, "POST", "/g1/v1/chat/completions", payload)
            self.assertEqual(st1, 429)
            self.assertEqual(calls["count"], 1)

            # Still blocked locally before admin reset
            st2, _, body2 = _request(port, "POST", "/g1/v1/chat/completions", payload)
            self.assertEqual(st2, 429)
            self.assertEqual(body2["error"]["code"], "upstream_cooldown")
            self.assertEqual(calls["count"], 1)

            # Admin reset clears both keystore cooldown and circuit breaker
            upstream.fail_429 = False
            st_r, _, _ = _request(
                port,
                "POST",
                f"/admin/api/groups/g1/keys/{key['id']}/reset-cooldown",
                headers={"Authorization": "Bearer admin-secret-token"},
            )
            self.assertEqual(st_r, 200)

            st3, _, _ = _request(port, "POST", "/g1/v1/chat/completions", payload)
            self.assertEqual(st3, 200)
            self.assertEqual(calls["count"], 2)
        finally:
            server.shutdown()
            server.server_close()
            upstream.shutdown()
            upstream.server_close()
            tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
