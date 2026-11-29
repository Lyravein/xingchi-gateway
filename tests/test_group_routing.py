"""Tes routing per grup (tes 14, 15, 19)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from xingchi_gateway.config import DEFAULT_USER_AGENT, create_config
from xingchi_gateway.server import create_server

from .helpers import (
    GATEWAY_KEY,
    UPSTREAM_KEY,
    GatewayTestCase,
)


class GroupRoutingTests(GatewayTestCase):
    def test_14_group_routing_uses_group_key_not_env_key(self):
        store = self.gateway_server.keystore
        store.add_group("gpt", "GPT Publik", "responses")
        store.add_key("gpt", "test-group-key-bukan-asli", "utama")
        self.upstream.fixture["responses_payload"] = {
            "id": "resp_group",
            "output": [],
            "usage": {},
        }
        status, _, _ = self.request(
            "POST",
            "/gpt/v1/chat/completions",
            {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "Halo"}]},
        )
        upstream_request = self.upstream.requests[-1]
        self.assertEqual(status, 200)
        self.assertEqual(
            upstream_request["headers"]["Authorization"],
            "Bearer test-group-key-bukan-asli",
        )

    def test_15_default_routing_still_uses_env_key(self):
        status, _, _ = self.post_chat(
            {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "Halo"}]}
        )
        self.assertEqual(status, 200)
        upstream_request = self.upstream.requests[-1]
        self.assertEqual(
            upstream_request["headers"]["Authorization"],
            "Bearer " + UPSTREAM_KEY,
        )

    def test_19_messages_group_models_200_chat_501(self):
        store = self.gateway_server.keystore
        store.add_group("messages", "Pesan", "messages")
        store.add_key("messages", "test-messages-key-bukan-asli", "utama")
        status, _, _ = self.request(
            "GET", "/messages/v1/models", gateway_key=GATEWAY_KEY
        )
        self.assertEqual(status, 200)
        status, _, body = self.request(
            "POST",
            "/messages/v1/chat/completions",
            {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "Halo"}]},
            gateway_key=GATEWAY_KEY,
        )
        self.assertEqual(status, 501)
        payload = json.loads(body)
        self.assertEqual(
            payload["error"]["code"], "protocol_not_implemented"
        )

    def test_44_group_failover_on_429_and_optional_env_key(self):
        seen_auth = []

        class RateLimitFirstKeyHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                auth = self.headers.get("Authorization", "")
                seen_auth.append(auth)
                if auth == "Bearer key-limit-1":
                    status = 429
                    body = b'{"error":{"message":"rate limited","code":"rate_limit"}}'
                else:
                    status = 200
                    body = b'{"id":"resp_ok","output":[],"usage":{}}'
                self.close_connection = True
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), RateLimitFirstKeyHandler)
        up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        up_thread.start()
        host, port = upstream.server_address

        config = create_config(
            api_key="",
            base_url=f"http://{host}:{port}",
            user_agent=DEFAULT_USER_AGENT,
            gateway_api_key=GATEWAY_KEY,
            keys_file=self.keys_path,
            admin_token="admin-secret-test",
        )
        server = create_server(config, port=0)
        server.keystore.add_group("pool", "Pool", "responses")
        server.keystore.add_key("pool", "key-limit-1", "k1")
        server.keystore.add_key("pool", "key-good-2", "k2")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            gw_port = server.server_address[1]
            # Rute default tanpa XINGCHI_API_KEY membalas 503
            status, body = self.request_port(
                gw_port,
                "POST",
                "/v1/chat/completions",
                {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "Hi"}]},
                authorization=GATEWAY_KEY,
            )
            self.assertEqual(status, 503)
            self.assertEqual(json.loads(body)["error"]["code"], "no_upstream_key")

            # Rute grup failover dari key-limit-1 (429) ke key-good-2 (200)
            status, _ = self.request_port(
                gw_port,
                "POST",
                "/pool/v1/chat/completions",
                {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "Hi"}]},
                authorization=GATEWAY_KEY,
            )
            self.assertEqual(status, 200)
            self.assertEqual(seen_auth, ["Bearer key-limit-1", "Bearer key-good-2"])

            # Request berikutnya langsung memakai key sehat tanpa menyentuh key-limit-1
            seen_auth.clear()
            status, _ = self.request_port(
                gw_port,
                "POST",
                "/pool/v1/chat/completions",
                {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "Hi"}]},
                authorization=GATEWAY_KEY,
            )
            self.assertEqual(status, 200)
            self.assertEqual(seen_auth, ["Bearer key-good-2"])
        finally:
            self.stop_admin_server(server, thread)
            upstream.shutdown()
            upstream.server_close()
            up_thread.join(timeout=2)

    def test_50_group_403_does_not_failover_or_cooldown_while_401_does(self):
        seen_auth = []
        mode = {"status": 403}

        class AuthVsForbiddenHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                auth = self.headers.get("Authorization", "")
                seen_auth.append(auth)
                if auth == "Bearer key-1":
                    status = mode["status"]
                    if status == 403:
                        body = b'{"error":{"message":"group dispatch locked","code":"client_not_allowed"}}'
                    else:
                        body = b'{"error":{"message":"invalid key","code":"invalid_api_key"}}'
                else:
                    status = 200
                    body = b'{"id":"resp_ok","output":[],"usage":{}}'
                self.close_connection = True
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), AuthVsForbiddenHandler)
        up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        up_thread.start()
        host, port = upstream.server_address

        config = create_config(
            api_key="",
            base_url=f"http://{host}:{port}",
            user_agent=DEFAULT_USER_AGENT,
            gateway_api_key=GATEWAY_KEY,
            keys_file=self.keys_path,
            admin_token="admin-secret-test",
        )
        server = create_server(config, port=0)
        server.keystore.add_group("pool403", "Pool403", "responses")
        k1 = server.keystore.add_key("pool403", "key-1", "k1")
        server.keystore.add_key("pool403", "key-2", "k2")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            gw_port = server.server_address[1]
            status, body = self.request_port(
                gw_port,
                "POST",
                "/pool403/v1/chat/completions",
                {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "Hi"}]},
                authorization=GATEWAY_KEY,
            )
            self.assertEqual(status, 403)
            self.assertEqual(json.loads(body)["error"]["code"], "client_not_allowed")
            self.assertEqual(seen_auth, ["Bearer key-1"])
            self.assertEqual(server.keystore.cooldown_remaining(k1["id"]), 0)

            # Reset round-robin pointer agar giliran berikut mulai dari key-1 lagi
            seen_auth.clear()
            mode["status"] = 401
            server.keystore._round_robin["pool403"] = 0
            status, _ = self.request_port(
                gw_port,
                "POST",
                "/pool403/v1/chat/completions",
                {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "Hi"}]},
                authorization=GATEWAY_KEY,
            )
            self.assertEqual(status, 200)
            self.assertEqual(seen_auth, ["Bearer key-1", "Bearer key-2"])
            self.assertGreater(server.keystore.cooldown_remaining(k1["id"]), 0)
        finally:
            self.stop_admin_server(server, thread)
            upstream.shutdown()
            upstream.server_close()
            up_thread.join(timeout=2)
