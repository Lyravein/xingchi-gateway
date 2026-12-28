"""Tes statistik usage (tes 31..35)."""

import json
import os
import tempfile
from datetime import datetime, timezone

from xingchi_gateway import stats
from xingchi_gateway.config import create_config

from .helpers import GATEWAY_KEY, UPSTREAM_KEY, GatewayTestCase

CHAT_BODY = {
    "model": "gpt-6.1-sol",
    "messages": [{"role": "user", "content": "Halo statistik"}],
}

RESPONSES_BODY = {"model": "gpt-6.1-sol", "input": "Halo statistik"}

class StatsTests(GatewayTestCase):
    def read_lines(self, path):
        with open(path, "r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def test_31_records_chat_and_responses_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "stats.jsonl")
            self.upstream.fixture["responses_payload"] = {
                "id": "resp_stats",
                "model": "gpt-6.1-sol",
                "output": [],
                "usage": {
                    "input_tokens": 7,
                    "output_tokens": 3,
                    "total_tokens": 10,
                },
            }
            server, thread = self.start_server(stats_file=path)
            try:
                port = server.server_address[1]
                status, _ = self.request_port(
                    port, "POST", "/v1/chat/completions", CHAT_BODY,
                    authorization=GATEWAY_KEY,
                )
                self.assertEqual(status, 200)
                status, _ = self.request_port(
                    port, "POST", "/v1/responses", RESPONSES_BODY,
                    authorization=GATEWAY_KEY,
                )
                self.assertEqual(status, 200)
            finally:
                self.stop_admin_server(server, thread)

            entries = self.read_lines(path)
            self.assertEqual(len(entries), 2)
            chat, responses = entries
            for entry in entries:
                for field in (
                    "ts", "route", "group", "endpoint", "model", "status",
                    "stream", "duration_ms", "prompt_tokens",
                    "completion_tokens", "key_label",
                ):
                    self.assertIn(field, entry)
            self.assertEqual(chat["endpoint"], "chat")
            self.assertEqual(chat["group"], "default")
            self.assertEqual(chat["key_label"], "env")
            self.assertEqual(chat["status"], 200)
            self.assertFalse(chat["stream"])
            self.assertEqual(chat["prompt_tokens"], 7)
            self.assertEqual(chat["completion_tokens"], 3)
            self.assertEqual(responses["endpoint"], "responses")
            self.assertEqual(responses["prompt_tokens"], 7)
            self.assertEqual(responses["completion_tokens"], 3)

    def test_32_summarize_groups_by_group_model_and_day(self):
        with tempfile.TemporaryDirectory() as directory:
            config = create_config(
                api_key=UPSTREAM_KEY,
                base_url=self.base_url,
                keys_file=self.keys_path,
                stats_file=os.path.join(directory, "stats.jsonl"),
            )
            rows = [
                ("2026-11-20T01:00:00Z", "gpt", "gpt-6.1-sol", 200, 10, 5),
                ("2026-11-20T02:00:00Z", "gpt", "gpt-6.1-sol", 500, 2, 0),
                ("2026-11-18T02:00:00Z", "lama", "model-lama", 200, 4, 4),
                ("2026-11-01T02:00:00Z", "lama", "model-lama", 200, 99, 99),
            ]
            for ts, group, model, status, prompt, completion in rows:
                stats.record(config, {
                    "ts": ts,
                    "group": group,
                    "model": model,
                    "status": status,
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                })

            now = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
            summary = stats.summarize(config, now=now)

            today = summary["today"]["groups"]["gpt"]
            self.assertEqual(today["count"], 2)
            self.assertEqual(today["errors"], 1)
            self.assertEqual(today["prompt_tokens"], 12)
            self.assertEqual(today["completion_tokens"], 5)
            self.assertEqual(
                summary["today"]["models"]["gpt-6.1-sol"]["count"], 2
            )
            self.assertNotIn("lama", summary["today"]["groups"])

            week = summary["last_7_days"]["groups"]
            self.assertEqual(week["gpt"]["count"], 2)
            self.assertEqual(week["lama"]["count"], 1)
            self.assertEqual(week["lama"]["prompt_tokens"], 4)
            self.assertEqual(len(summary["recent"]), 4)
            self.assertEqual(summary["recent"][0]["ts"], "2026-11-20T02:00:00Z")

    def test_http_200_sse_errors_count_in_today_and_week_aggregates(self):
        with tempfile.TemporaryDirectory() as directory:
            config = create_config(
                api_key=UPSTREAM_KEY,
                base_url=self.base_url,
                keys_file=self.keys_path,
                stats_file=os.path.join(directory, "stats.jsonl"),
            )
            stats.record(config, {
                "ts": "2026-11-20T01:00:00Z",
                "group": "gpt",
                "model": "m",
                "status": 200,
                "error": "server_error: stream failed",
            })
            stats.record(config, {
                "ts": "2026-11-19T01:00:00Z",
                "group": "gpt",
                "model": "m",
                "status": 200,
                "error_type": "upstream_stream_error",
            })
            summary = stats.summarize(
                config, now=datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
            )
            self.assertEqual(summary["today"]["groups"]["gpt"]["errors"], 1)
            self.assertEqual(
                summary["last_7_days"]["groups"]["gpt"]["errors"], 2
            )

    def test_stats_write_and_rotation_tighten_existing_file_permissions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "stats.jsonl")
            backup = path + ".1"
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("existing stats data that will rotate")
            with open(backup, "w", encoding="utf-8") as handle:
                handle.write("older stats data")
            os.chmod(path, 0o644)
            os.chmod(backup, 0o644)
            config = create_config(
                api_key=UPSTREAM_KEY,
                base_url=self.base_url,
                keys_file=self.keys_path,
                stats_file=path,
            )
            original = stats.MAX_BYTES
            stats.MAX_BYTES = 1
            try:
                stats.record(config, {
                    "ts": "2026-11-20T00:00:00Z",
                    "group": "gpt",
                    "model": "m",
                    "status": 200,
                })
            finally:
                stats.MAX_BYTES = original
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
            self.assertEqual(os.stat(backup).st_mode & 0o777, 0o600)

    def test_33_rotation_creates_backup_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "stats.jsonl")
            config = create_config(
                api_key=UPSTREAM_KEY,
                base_url=self.base_url,
                keys_file=self.keys_path,
                stats_file=path,
            )
            original = stats.MAX_BYTES
            stats.MAX_BYTES = 10
            try:
                stats.record(config, {
                    "ts": "2026-11-20T00:00:00Z",
                    "group": "gpt",
                    "model": "m",
                    "status": 200,
                })
                stats.record(config, {
                    "ts": "2026-11-20T00:00:01Z",
                    "group": "gpt",
                    "model": "m",
                    "status": 200,
                })
            finally:
                stats.MAX_BYTES = original
            self.assertTrue(os.path.exists(path))
            self.assertTrue(os.path.exists(path + ".1"))
            self.assertEqual(len(self.read_lines(path)), 1)

    def test_34_admin_stats_endpoint_and_page(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "stats.jsonl")
            server, thread = self.start_server(
                admin_token="admin-secret-test", stats_file=path
            )
            try:
                port = server.server_address[1]
                status, _ = self.request_port(port, "GET", "/admin/api/stats")
                self.assertEqual(status, 401)
                status, body = self.request_port(
                    port, "GET", "/admin/api/stats",
                    authorization="admin-secret-test",
                )
                self.assertEqual(status, 200)
                payload = json.loads(body)
                self.assertTrue(payload["enabled"])
                self.assertIn("today", payload)
                self.assertIn("recent", payload)
                status, page = self.request_port(port, "GET", "/admin")
                self.assertEqual(status, 200)
                self.assertIn("Usage", page.decode("utf-8"))
            finally:
                self.stop_admin_server(server, thread)

    def test_35_stats_off_disables_recording(self):
        os.environ["GATEWAY_STATS_FILE"] = "off"
        try:
            config = create_config(
                api_key=UPSTREAM_KEY, keys_file=self.keys_path
            )
            self.assertEqual(config.stats_file, "")
        finally:
            os.environ.pop("GATEWAY_STATS_FILE", None)

        default_path = os.path.join(self.keys_dir.name, "stats.jsonl")
        before = os.path.getsize(default_path) if os.path.exists(default_path) else 0

        server, thread = self.start_server(
            stats_file="off", admin_token="admin-secret-test"
        )
        try:
            self.assertEqual(server.gateway_config.stats_file, "")
            port = server.server_address[1]
            status, _ = self.request_port(
                port, "POST", "/v1/chat/completions", CHAT_BODY,
                authorization=GATEWAY_KEY,
            )
            self.assertEqual(status, 200)
            status, body = self.request_port(
                port, "GET", "/admin/api/stats",
                authorization="admin-secret-test",
            )
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body), {"enabled": False})
        finally:
            self.stop_admin_server(server, thread)

        after = os.path.getsize(default_path) if os.path.exists(default_path) else 0
        self.assertEqual(after, before)

    def test_46_summarize_includes_rotated_backup_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "stats.jsonl")
            config = create_config(
                api_key=UPSTREAM_KEY,
                base_url=self.base_url,
                keys_file=self.keys_path,
                stats_file=path,
            )
            original = stats.MAX_BYTES
            stats.MAX_BYTES = 10
            try:
                stats.record(config, {
                    "ts": "2026-11-20T00:00:00Z",
                    "group": "gpt",
                    "model": "m",
                    "status": 200,
                    "prompt_tokens": 5,
                    "completion_tokens": 2,
                })
                stats.record(config, {
                    "ts": "2026-11-20T00:00:01Z",
                    "group": "gpt",
                    "model": "m",
                    "status": 200,
                    "prompt_tokens": 7,
                    "completion_tokens": 3,
                })
            finally:
                stats.MAX_BYTES = original

            now = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
            summary = stats.summarize(config, now=now)
            today_gpt = summary["today"]["groups"]["gpt"]
            self.assertEqual(today_gpt["count"], 2)
            self.assertEqual(today_gpt["prompt_tokens"], 12)
            self.assertEqual(today_gpt["completion_tokens"], 5)

    def test_58_stats_tracks_compacted_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "stats.jsonl")
            config = create_config(
                api_key=UPSTREAM_KEY,
                base_url=self.base_url,
                keys_file=self.keys_path,
                stats_file=path,
            )
            stats.record(config, {
                "ts": "2026-11-20T01:00:00Z",
                "group": "gpt",
                "model": "m",
                "status": 200,
                "compacted": 30,
                "prompt_tokens": 100,
                "completion_tokens": 10,
            })
            stats.record(config, {
                "ts": "2026-11-20T02:00:00Z",
                "group": "gpt",
                "model": "m",
                "status": 200,
                "compacted": 0,
                "prompt_tokens": 50,
                "completion_tokens": 5,
            })
            summary = stats.summarize(
                config, now=datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
            )
            self.assertEqual(summary["today"]["groups"]["gpt"]["compacted"], 1)
            self.assertEqual(summary["last_7_days"]["groups"]["gpt"]["compacted"], 1)

    def test_70_stats_summarize_cache_and_invalidation(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "stats.jsonl")
            config = create_config(
                api_key=UPSTREAM_KEY,
                base_url=self.base_url,
                keys_file=self.keys_path,
                stats_file=path,
            )
            stats.record(config, {
                "ts": "2026-11-20T01:00:00Z",
                "group": "gpt",
                "model": "m",
                "status": 200,
                "prompt_tokens": 10,
                "completion_tokens": 5,
            })
            now = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
            s1 = stats.summarize(config, now=now)
            self.assertEqual(s1["today"]["groups"]["gpt"]["count"], 1)

            with patch.object(stats, "_parse_entries", side_effect=AssertionError("should use cache")):
                s2 = stats.summarize(config, now=now)
            self.assertEqual(s2["today"]["groups"]["gpt"]["count"], 1)

            stats.record(config, {
                "ts": "2026-11-20T02:00:00Z",
                "group": "gpt",
                "model": "m",
                "status": 200,
                "prompt_tokens": 20,
                "completion_tokens": 7,
            })
            s3 = stats.summarize(config, now=now)
            self.assertEqual(s3["today"]["groups"]["gpt"]["count"], 2)
            self.assertEqual(s3["today"]["groups"]["gpt"]["prompt_tokens"], 30)

    def test_76_stats_tracks_cached_tokens_from_chat_and_responses(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "stats.jsonl")
            self.upstream.fixture["responses_payload"] = {
                "id": "resp_cached",
                "model": "gpt-6.1-sol",
                "output": [],
                "usage": {
                    "input_tokens": 1000,
                    "input_tokens_details": {"cached_tokens": 800},
                    "output_tokens": 50,
                    "output_tokens_details": {"reasoning_tokens": 20},
                    "total_tokens": 1050,
                },
            }
            server, thread = self.start_server(
                stats_file=path, admin_token="admin-secret-test"
            )
            try:
                port = server.server_address[1]
                st1, _ = self.request_port(
                    port, "POST", "/v1/chat/completions", CHAT_BODY,
                    authorization=GATEWAY_KEY,
                )
                self.assertEqual(st1, 200)
                st2, _ = self.request_port(
                    port, "POST", "/v1/responses", RESPONSES_BODY,
                    authorization=GATEWAY_KEY,
                )
                self.assertEqual(st2, 200)

                st3, body = self.request_port(
                    port, "GET", "/admin/api/stats",
                    authorization="admin-secret-test",
                )
                self.assertEqual(st3, 200)
                summary = json.loads(body)
                self.assertEqual(
                    summary["today"]["groups"]["default"]["cached_tokens"], 1600
                )
                self.assertEqual(
                    summary["last_7_days"]["models"]["gpt-6.1-sol"]["cached_tokens"], 1600
                )
            finally:
                self.stop_admin_server(server, thread)

    def test_90_stats_records_detailed_message_turns_tools_session_and_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "stats.jsonl")
            self.upstream.fixture["responses_payload"] = {
                "id": "resp_detail",
                "model": "gpt-6.1-sol",
                "output": [],
                "usage": {
                    "input_tokens": 500,
                    "output_tokens": 25,
                    "total_tokens": 525,
                },
            }
            server, thread = self.start_server(
                stats_file=path, admin_token="admin-secret-test"
            )
            try:
                port = server.server_address[1]
                chat_with_tools = {
                    "model": "gpt-6.1-sol",
                    "tools": [
                        {"type": "function", "function": {"name": "read_file", "parameters": {}}},
                        {"type": "function", "function": {"name": "grep", "parameters": {}}},
                    ],
                    "messages": [
                        {"role": "system", "content": "Be concise."},
                        {"role": "user", "content": "Inspect app"},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
                                {"id": "c2", "type": "function", "function": {"name": "grep", "arguments": "{}"}},
                            ],
                        },
                        {"role": "tool", "tool_call_id": "c1", "content": "file body"},
                        {"role": "tool", "tool_call_id": "c2", "content": "match"},
                        {"role": "assistant", "content": "Done checking."},
                        {"role": "user", "content": "Now fix it"},
                    ],
                }
                st1, _ = self.request_port(
                    port, "POST", "/v1/chat/completions", chat_with_tools,
                    authorization=GATEWAY_KEY,
                )
                self.assertEqual(st1, 200)

                # Simulate upstream 401 error with secret-like token to verify sanitization
                self.upstream.fixture["responses_status"] = 401
                self.upstream.fixture["responses_payload"] = {
                    "error": {
                        "message": "User account is not active for sk-secret1234567890",
                        "code": "account_inactive",
                    }
                }
                st2, _ = self.request_port(
                    port, "POST", "/v1/chat/completions", CHAT_BODY,
                    authorization=GATEWAY_KEY,
                )
                self.assertEqual(st2, 401)
            finally:
                self.stop_admin_server(server, thread)

            entries = self.read_lines(path)
            self.assertEqual(len(entries), 2)
            ok_entry, err_entry = entries
            self.assertEqual(ok_entry["input_items"], 7)
            self.assertEqual(ok_entry["user_msgs"], 2)
            self.assertEqual(ok_entry["assistant_turns"], 2)
            self.assertEqual(ok_entry["tool_calls"], 2)
            self.assertEqual(ok_entry["tool_outputs"], 2)
            self.assertEqual(ok_entry["tools_count"], 2)
            self.assertGreater(ok_entry["msg_chars"], 20)
            self.assertEqual(len(ok_entry.get("session_tag", "")), 8)
            self.assertNotIn("error", ok_entry)

            self.assertEqual(err_entry["status"], 401)
            self.assertIn("account_inactive", err_entry["error"])
            self.assertIn("User account is not active", err_entry["error"])
            self.assertNotIn("sk-secret1234567890", err_entry["error"])
            self.assertIn("[redacted]", err_entry["error"])

    def test_97_upstream_headers_recorded_for_stream_and_non_stream(self):
        import uuid

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "stats.jsonl")
            self.upstream.fixture["responses_payload"] = {
                "id": "resp_hdr",
                "model": "gpt-6.1-sol",
                "output": [],
                "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
            }
            server, thread = self.start_server(
                stats_file=path, admin_token="admin-secret-test"
            )
            try:
                port = server.server_address[1]
                status, _ = self.request_port(
                    port, "POST", "/v1/chat/completions", CHAT_BODY,
                    authorization=GATEWAY_KEY,
                )
                self.assertEqual(status, 200)

                self.upstream.fixture["responses_content_type"] = "text/event-stream"
                self.upstream.fixture["responses_events"] = [
                    {
                        "type": "response.created",
                        "data": {
                            "type": "response.created",
                            "response": {"id": "resp_hdr_s", "status": "in_progress"},
                        },
                    },
                    {
                        "type": "response.output_text.delta",
                        "data": {"type": "response.output_text.delta", "delta": "Hai"},
                    },
                    {
                        "type": "response.completed",
                        "data": {
                            "type": "response.completed",
                            "response": {
                                "id": "resp_hdr_s",
                                "status": "completed",
                                "usage": {
                                    "input_tokens": 4,
                                    "output_tokens": 1,
                                    "total_tokens": 5,
                                },
                            },
                        },
                    },
                ]
                stream_body = dict(CHAT_BODY, stream=True)
                status, _ = self.request_port(
                    port, "POST", "/v1/chat/completions", stream_body,
                    authorization=GATEWAY_KEY,
                )
                self.assertEqual(status, 200)

                status, body = self.request_port(
                    port, "GET", "/admin/api/stats",
                    authorization="admin-secret-test",
                )
                self.assertEqual(status, 200)
                recent = json.loads(body)["recent"]
            finally:
                self.stop_admin_server(server, thread)

            entries = self.read_lines(path)
            self.assertEqual(len(entries), 2)
            for entry in entries:
                headers = entry["upstream_headers"]
                self.assertNotIn("Authorization", headers)
                for key in (
                    "User-Agent", "originator", "OpenAI-Beta",
                    "Accept", "Content-Type", "session_id",
                ):
                    self.assertIn(key, headers)
                self.assertEqual(headers["originator"], "codex_cli_rs")
                self.assertEqual(headers["OpenAI-Beta"], "responses=experimental")
                self.assertEqual(headers["Content-Type"], "application/json")
                self.assertIn("codex", headers["User-Agent"].lower())
                uuid.UUID(headers["session_id"])
                self.assertNotIn(UPSTREAM_KEY, json.dumps(entry))

            non_stream = next(e for e in entries if not e["stream"])
            streamed = next(e for e in entries if e["stream"])
            self.assertEqual(non_stream["upstream_headers"]["Accept"], "application/json")
            self.assertEqual(streamed["upstream_headers"]["Accept"], "text/event-stream")

            recent_by_stream = {r["stream"]: r for r in recent}
            self.assertEqual(len(recent_by_stream), 2)
            self.assertEqual(
                recent_by_stream[False]["upstream_headers"]["Accept"],
                "application/json",
            )
            self.assertEqual(
                recent_by_stream[True]["upstream_headers"]["Accept"],
                "text/event-stream",
            )
            for record in recent:
                self.assertNotIn("Authorization", record["upstream_headers"])
                self.assertNotIn(UPSTREAM_KEY, json.dumps(record))
