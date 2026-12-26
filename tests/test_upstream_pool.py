"""Tes connection pooling upstream berbasis stdlib http.client."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from xingchi_gateway.config import GatewayConfig, create_config
from xingchi_gateway.upstream import _POOL, request_upstream

from .helpers import GATEWAY_KEY, UPSTREAM_KEY, GatewayTestCase


class UpstreamPoolTests(GatewayTestCase):
    def test_generated_codex_user_agent_and_override(self):
        from xingchi_gateway.config import default_codex_user_agent
        from xingchi_gateway.upstream import upstream_headers

        default_config = create_config(api_key="edge-key", base_url="http://127.0.0.1:1")
        default_headers = upstream_headers(default_config)
        self.assertEqual(
            default_headers["User-Agent"],
            default_codex_user_agent(),
        )
        self.assertTrue(default_headers["User-Agent"].startswith("codex_cli_rs/0.177.3 ("))

        override_config = create_config(
            api_key="edge-key",
            base_url="http://127.0.0.1:1",
            user_agent="custom-agent/1.0",
        )
        self.assertEqual(
            upstream_headers(override_config)["User-Agent"],
            "custom-agent/1.0",
        )

    def test_upstream_headers_stream_and_edge_cases(self):
        from xingchi_gateway.upstream import upstream_headers

        config = create_config(
            api_key="edge-key",
            base_url="http://127.0.0.1:1",
            originator="  codex_cli_rs  ",
            openai_beta=" off ",
            user_agent="custom-agent/1.0",
        )

        json_headers = upstream_headers(config, body=b'{"stream":false}')
        stream_headers = upstream_headers(config, body=b'{"stream":true}')
        malformed_headers = upstream_headers(config, body=b"not-json")

        self.assertEqual(json_headers["Accept"], "application/json")
        self.assertEqual(malformed_headers["Accept"], "application/json")
        self.assertEqual(stream_headers["Accept"], "text/event-stream")
        self.assertEqual(json_headers["originator"], "codex_cli_rs")
        self.assertEqual(json_headers["User-Agent"], "custom-agent/1.0")
        self.assertNotIn("OpenAI-Beta", json_headers)

    def test_direct_config_header_normalization_and_session_validation(self):
        from xingchi_gateway.config import default_codex_user_agent
        from xingchi_gateway.upstream import upstream_headers

        defaults = upstream_headers(GatewayConfig(api_key="edge-key"))
        self.assertEqual(defaults["User-Agent"], default_codex_user_agent())

        config = GatewayConfig(
            api_key="edge-key", user_agent="", originator=None, openai_beta=None
        )
        headers = upstream_headers(config)
        self.assertEqual(headers["User-Agent"], default_codex_user_agent())
        self.assertEqual(headers["originator"], "codex_cli_rs")
        self.assertEqual(headers["OpenAI-Beta"], "responses=experimental")
        self.assertNotIn("None", headers.values())

        disabled_beta = GatewayConfig(api_key="edge-key", openai_beta="off")
        self.assertNotIn("OpenAI-Beta", upstream_headers(disabled_beta))
        self.assertEqual(
            upstream_headers(config, body={"stream": True})["Accept"],
            "text/event-stream",
        )

        for session_id in ("bad\x01id", "bad€id"):
            with self.subTest(session_id=session_id):
                self.assertNotIn(
                    "session_id", upstream_headers(config, session_id=session_id)
                )
        self.assertEqual(
            upstream_headers(config, session_id=" valid-id ")["session_id"],
            "valid-id",
        )

    def test_deeply_nested_json_body_keeps_default_accept(self):
        from xingchi_gateway.upstream import upstream_headers

        deep_json = b"[" * 2000 + b'{"stream":true}' + b"]" * 2000
        headers = upstream_headers(create_config(api_key="edge-key"), body=deep_json)
        self.assertEqual(headers["Accept"], "application/json")

    def test_55_reuses_keep_alive_connection_and_retries_stale_socket(self):
        client_ports = []
        close_after_first = {"enabled": False}

        class KeepAliveHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_GET(self):
                client_ports.append(self.client_address[1])
                body = json.dumps({"ok": True}).encode("utf-8")
                if close_after_first["enabled"] and len(client_ports) == 1:
                    self.close_connection = True
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body)
                    return

                self.close_connection = False
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), KeepAliveHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        host, port = server.server_address
        config = create_config(
            api_key=UPSTREAM_KEY,
            base_url=f"http://{host}:{port}",
            keys_file=self.keys_path,
        )
        try:
            r1 = request_upstream(config, "GET", "/v1/models")
            r1.read()
            r1.close()

            r2 = request_upstream(config, "GET", "/v1/models")
            r2.read()
            r2.close()

            self.assertEqual(len(client_ports), 2)
            self.assertEqual(client_ports[0], client_ports[1])

            # Simulasikan socket idle di pool ditutup paksa oleh server
            key = ("http", host, port)
            with _POOL._lock:
                bucket = _POOL._idle.get(key, [])
                self.assertTrue(len(bucket) >= 1)
                idle_conn, _ = bucket[-1]
                idle_conn.close()

            r3 = request_upstream(config, "GET", "/v1/models")
            self.assertEqual(r3.status, 200)
            r3.read()
            r3.close()
            self.assertEqual(len(client_ports), 3)
            self.assertNotEqual(client_ports[2], client_ports[0])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_91_read_stream_response_enforces_line_and_event_limits(self):
        import io
        from unittest.mock import patch
        from xingchi_gateway import upstream
        from xingchi_gateway.upstream import UpstreamStreamError

        with patch.object(upstream, "_MAX_SSE_LINE_BYTES", 12), patch.object(
            upstream, "_MAX_SSE_EVENT_BYTES", 20
        ):
            # Boundary-sized: line len == 12 accepted, total event 19 <= 20.
            ok = list(
                upstream.read_stream_response(
                    io.BytesIO(b"event: e\ndata: 12345\n\n")
                )
            )
            self.assertEqual(ok, [("e", "12345")])

            with self.assertRaises(UpstreamStreamError) as ctx:
                list(upstream.read_stream_response(io.BytesIO(b"data: 123456789\n")))
            self.assertEqual(ctx.exception.reason, "sse_line_too_large")

            with self.assertRaises(UpstreamStreamError) as ctx:
                list(
                    upstream.read_stream_response(
                        io.BytesIO(b"data: 12345\ndata: 12345\n\n")
                    )
                )
            self.assertEqual(ctx.exception.reason, "sse_event_too_large")

    def test_65_undrained_sse_stream_does_not_poison_pool(self):
        from xingchi_gateway.upstream import read_stream_response

        received = []

        class ChunkedKeepAliveSseHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                received.append(self.client_address[1])
                self.close_connection = False
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                try:
                    for part in (
                        b'event: response.completed\ndata: {"type":"response.completed","response":{"id":"r1"}}\n\n',
                        b"data: [DONE]\n\n",
                    ):
                        self.wfile.write(f"{len(part):x}\r\n".encode("ascii") + part + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    pass

        up = ThreadingHTTPServer(("127.0.0.1", 0), ChunkedKeepAliveSseHandler)
        up.daemon_threads = True
        up_thread = threading.Thread(target=up.serve_forever, daemon=True)
        up_thread.start()
        host, port = up.server_address
        config = create_config(
            api_key=UPSTREAM_KEY,
            base_url=f"http://{host}:{port}",
            keys_file=self.keys_path,
        )
        key = ("http", host, port)
        try:
            r1 = request_upstream(config, "POST", "/v1/responses", b"{}")
            for event_name, _ in read_stream_response(r1):
                if event_name == "response.completed":
                    break
            r1.close()

            with _POOL._lock:
                pooled_after_undrained = len(_POOL._idle.get(key, []))
            self.assertEqual(pooled_after_undrained, 0)

            r2 = request_upstream(config, "POST", "/v1/responses", b"{}")
            r2.read()
            r2.close()
            self.assertEqual(len(received), 2)
        finally:
            up.shutdown()
            up.server_close()
            up_thread.join(timeout=2)

    def test_66_server_and_pool_socket_tuning(self):
        import socket
        from xingchi_gateway.server import GatewayHandler, GatewayServer

        self.assertGreaterEqual(GatewayServer.request_queue_size, 64)
        self.assertTrue(GatewayHandler.disable_nagle_algorithm)
        self.assertIsNotNone(GatewayHandler.timeout)
        self.assertGreaterEqual(_POOL.max_idle, 16)
        self.assertGreaterEqual(_POOL.idle_ttl, 60.0)

        conn, _ = _POOL.acquire("http", "127.0.0.1", self.upstream.server_address[1], 2.0)
        try:
            conn.connect()
            self.assertEqual(
                conn.sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY), 1
            )
        finally:
            conn.close()
