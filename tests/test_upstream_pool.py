"""Tes connection pooling upstream berbasis stdlib http.client."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from xingchi_gateway.config import create_config
from xingchi_gateway.upstream import _POOL, request_upstream

from .helpers import UPSTREAM_KEY, GatewayTestCase


class UpstreamPoolTests(GatewayTestCase):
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
