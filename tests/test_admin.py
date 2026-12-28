"""Tes halaman dan API admin (tes 16..18, 20..25)."""

import http.client
import json
import os
import re
import shutil
import subprocess
import unittest

from .helpers import ADMIN_HTML_PATH, GatewayTestCase


class AdminTests(GatewayTestCase):
    def test_16_admin_404_without_token_and_401_with_wrong_token(self):
        status, _ = self.request_port(
            self.gateway_port, "GET", "/admin/api/groups"
        )
        self.assertEqual(status, 404)

        server, thread = self.start_admin_server("admin-secret-test")
        try:
            port = server.server_address[1]
            status, _ = self.request_port(port, "GET", "/admin/api/groups")
            self.assertEqual(status, 401)
            status, _ = self.request_port(
                port,
                "GET",
                "/admin/api/groups",
                authorization="admin-secret-test",
            )
            self.assertEqual(status, 200)
        finally:
            self.stop_admin_server(server, thread)

    def test_17_admin_add_key_validation_failure_not_saved(self):
        store = self.gateway_server.keystore
        store.add_group("gpt", "GPT", "responses")
        server, thread = self.start_admin_server("admin-secret-test")
        try:
            port = server.server_address[1]
            self.upstream.fixture["models_status"] = 403
            self.upstream.fixture["models_payload"] = {
                "error": {"message": "client_not_allowed", "code": "client_not_allowed"}
            }
            status, body = self.request_port(
                port,
                "POST",
                "/admin/api/groups/gpt/keys",
                {"secret": "test-key-bukan-asli", "label": "ditolak"},
                authorization="admin-secret-test",
            )
            self.assertEqual(status, 403)
            payload = json.loads(body)
            self.assertIn("error", payload)
            self.assertEqual(store.get_group("gpt").get("keys"), [])
        finally:
            self.stop_admin_server(server, thread)

    def test_18_admin_groups_masks_full_secret(self):
        store = self.gateway_server.keystore
        store.add_group("gpt", "GPT", "responses")
        store.add_key("gpt", "test-key-bukan-asli-1234", "utama")
        server, thread = self.start_admin_server("admin-secret-test")
        try:
            port = server.server_address[1]
            status, body = self.request_port(
                port,
                "GET",
                "/admin/api/groups",
                authorization="admin-secret-test",
            )
            self.assertEqual(status, 200)
            text = body.decode("utf-8")
            self.assertNotIn("test-key-bukan-asli-1234", text)
            payload = json.loads(text)
            self.assertEqual(payload["groups"][0]["keys"][0]["last4"], "1234")
        finally:
            self.stop_admin_server(server, thread)

    def test_20_admin_page_served_without_authorization(self):
        server, thread = self.start_admin_server("admin-secret-test")
        try:
            port = server.server_address[1]
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            connection.request("GET", "/admin")
            response = connection.getresponse()
            status = response.status
            content_type = response.getheader("Content-Type", "")
            body = response.read().decode("utf-8")
            connection.close()
            self.assertEqual(status, 200)
            self.assertIn("text/html", content_type)
            self.assertIn("<html", body)
            self.assertIn("Admin token", body)
        finally:
            self.stop_admin_server(server, thread)

    def test_21_admin_api_still_requires_token(self):
        server, thread = self.start_admin_server("admin-secret-test")
        try:
            port = server.server_address[1]
            status, _ = self.request_port(port, "GET", "/admin/api/groups")
            self.assertEqual(status, 401)
        finally:
            self.stop_admin_server(server, thread)

    def test_22_admin_page_404_without_configured_token(self):
        status, _ = self.request_port(self.gateway_port, "GET", "/admin")
        self.assertEqual(status, 404)

    @unittest.skipUnless(shutil.which("node"), "node tidak tersedia")
    def test_23_admin_page_script_parses_with_node(self):
        page = ADMIN_HTML_PATH.read_text(encoding="utf-8")
        match = re.search(r"<script>(.*?)</script>", page, re.S)
        self.assertIsNotNone(match)
        path = os.path.join(self.keys_dir.name, "admin-page.js")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(match.group(1))
        result = subprocess.run(
            ["node", "--check", path], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_24_admin_page_missing_returns_500(self):
        from xingchi_gateway import admin as admin_module

        server, thread = self.start_admin_server("admin-secret-test")
        original = admin_module.ADMIN_PAGE
        admin_module.ADMIN_PAGE = None
        try:
            port = server.server_address[1]
            status, body = self.request_port(port, "GET", "/admin")
            self.assertEqual(status, 500)
            payload = json.loads(body)
            self.assertEqual(payload["error"]["code"], "admin_page_missing")
        finally:
            admin_module.ADMIN_PAGE = original
            self.stop_admin_server(server, thread)

    def test_25_admin_page_group_form_reports_errors(self):
        page = ADMIN_HTML_PATH.read_text(encoding="utf-8")
        match = re.search(r"<script>(.*?)</script>", page, re.S)
        self.assertIsNotNone(match)
        script = match.group(1)
        self.assertIn('id="groupResult"', page)
        self.assertIn("groupResult", script)
        self.assertIn("catch", script)

    def test_47_detect_protocol_false_when_upstream_unreachable(self):
        from xingchi_gateway.admin import detect_protocol
        from xingchi_gateway.config import create_config

        class DummyHandler:
            config = create_config(
                api_key="test-key",
                base_url="http://127.0.0.1:1",
                upstream_timeout=0.2,
                keys_file=self.keys_path,
            )

        protocol, detected = detect_protocol(DummyHandler(), "test-key")
        self.assertEqual(protocol, "responses")
        self.assertFalse(detected)

    def test_57_admin_reset_cooldown_endpoint_and_ui_controls(self):
        server, thread = self.start_admin_server("admin-secret-test")
        try:
            store = server.keystore
            store.add_group("gpt", "GPT", "responses")
            k1 = store.add_key("gpt", "test-key-bukan-asli-1", "satu")
            store.mark_key_failed(k1["id"], 120.0)
            self.assertGreater(store.cooldown_remaining(k1["id"]), 0)

            port = server.server_address[1]
            status, body = self.request_port(
                port,
                "POST",
                f"/admin/api/groups/gpt/keys/{k1['id']}/reset-cooldown",
                authorization="admin-secret-test",
            )
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body), {"reset": True})
            self.assertEqual(store.cooldown_remaining(k1["id"]), 0)

            status404, _ = self.request_port(
                port,
                "POST",
                "/admin/api/groups/gpt/keys/missing-id/reset-cooldown",
                authorization="admin-secret-test",
            )
            self.assertEqual(status404, 404)
        finally:
            self.stop_admin_server(server, thread)

        page = ADMIN_HTML_PATH.read_text(encoding="utf-8")
        self.assertIn("refreshBtn", page)
        self.assertIn("resetCooldown", page)
        self.assertIn("Last 7 days", page)

    def test_78_admin_page_displays_cache_column(self):
        page = ADMIN_HTML_PATH.read_text(encoding="utf-8")
        self.assertIn("cached_tokens", page)
        self.assertIn("Cache", page)

    def test_92_admin_add_key_reports_effective_protocol_for_non_empty_group(self):
        store = self.gateway_server.keystore
        store.add_group("gpt", "GPT", "chat")
        store.add_key("gpt", "test-key-bukan-asli-1111", "utama")
        server, thread = self.start_admin_server("admin-secret-test")
        try:
            port = server.server_address[1]
            for payload in (
                {"secret": "test-key-bukan-asli-2222", "label": "dua", "protocol": "messages"},
                {"secret": "test-key-bukan-asli-3333", "label": "tiga"},
            ):
                status, body = self.request_port(
                    port,
                    "POST",
                    "/admin/api/groups/gpt/keys",
                    payload,
                    authorization="admin-secret-test",
                )
                self.assertEqual(status, 200)
                response = json.loads(body)
                self.assertEqual(response["protocol"], "chat")
                self.assertFalse(response["detected"])
            self.assertEqual(store.get_group("gpt")["protocol"], "chat")
        finally:
            self.stop_admin_server(server, thread)

    def test_91_admin_page_displays_detailed_message_log_and_filters(self):
        page = ADMIN_HTML_PATH.read_text(encoding="utf-8")
        for token in (
            "assistant_turns",
            "input_items",
            "tool_calls",
            "session_tag",
            "Inspect payload",
            "Filter recent requests by status",
            "logoutBtn",
        ):
            self.assertIn(token, page)

    def test_93_admin_upstream_headers_endpoint_redacts_authorization(self):
        from .helpers import UPSTREAM_KEY

        server, thread = self.start_admin_server("admin-secret-test")
        try:
            port = server.server_address[1]
            status, _ = self.request_port(port, "GET", "/admin/api/upstream-headers")
            self.assertEqual(status, 401)
            status, body = self.request_port(
                port, "GET", "/admin/api/upstream-headers",
                authorization="admin-secret-test",
            )
            self.assertEqual(status, 200)
            text = body.decode("utf-8")
            payload = json.loads(text)
            headers = payload["headers"]
            self.assertEqual(headers["originator"], "codex_cli_rs")
            self.assertTrue(headers["User-Agent"])
            self.assertEqual(headers["OpenAI-Beta"], "responses=experimental")
            self.assertEqual(headers["Content-Type"], "application/json")
            self.assertTrue(payload["openai_beta_enabled"])
            self.assertIn("text/event-stream", payload["accept_rule"])
            self.assertTrue(payload["prompt_cache_key_enabled"])
            self.assertEqual(payload["session_id_rule"], "UUID derived from prompt_cache_key")
            self.assertEqual(payload["authorization"], "Bearer <redacted>")
            self.assertNotIn("Authorization", headers)
            self.assertNotIn(UPSTREAM_KEY, text)
        finally:
            self.stop_admin_server(server, thread)

    def test_94_admin_upstream_headers_disabled_openai_beta_and_cache_key(self):
        server, thread = self.start_server(
            admin_token="admin-secret-test",
            openai_beta="off",
            prompt_cache_key_enabled=False,
        )
        try:
            port = server.server_address[1]
            status, body = self.request_port(
                port, "GET", "/admin/api/upstream-headers",
                authorization="admin-secret-test",
            )
            self.assertEqual(status, 200)
            payload = json.loads(body)
            self.assertFalse(payload["openai_beta_enabled"])
            self.assertNotIn("OpenAI-Beta", payload["headers"])
            self.assertFalse(payload["prompt_cache_key_enabled"])
            self.assertEqual(
                payload["session_id_rule"], "disabled (GATEWAY_PROMPT_CACHE_KEY=off)"
            )
        finally:
            self.stop_admin_server(server, thread)

    def test_95_admin_upstream_headers_works_with_stats_disabled(self):
        server, thread = self.start_server(
            admin_token="admin-secret-test", stats_file="off"
        )
        try:
            self.assertEqual(server.gateway_config.stats_file, "")
            port = server.server_address[1]
            status, body = self.request_port(
                port, "GET", "/admin/api/upstream-headers",
                authorization="admin-secret-test",
            )
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)["authorization"], "Bearer <redacted>")
        finally:
            self.stop_admin_server(server, thread)

    def test_96_admin_page_has_upstream_headers_card_and_per_request_headers(self):
        page = ADMIN_HTML_PATH.read_text(encoding="utf-8")
        for token in (
            'id="headerProfile"',
            "Upstream headers",
            "Live outbound config (Authorization redacted)",
            "loadHeaderProfile",
            "/admin/api/upstream-headers",
            "upstream_headers",
            "Bearer <redacted>",
        ):
            self.assertIn(token, page)
        # Dynamic values must never be injected via innerHTML.
        self.assertNotIn("innerHTML", page)
