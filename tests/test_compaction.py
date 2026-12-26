"""Tests for optional input compaction and tool-output pruning."""

import io
import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from xingchi_gateway.compaction import (
    compact_input_items,
    is_agent_payload,
    is_input_limit_error,
)
from xingchi_gateway.config import DEFAULT_USER_AGENT, create_config
from xingchi_gateway.server import create_server

from .helpers import GATEWAY_KEY, UPSTREAM_KEY, GatewayTestCase

TURN_LIMIT_ERROR = {
    "error": {
        "code": "session_turn_limit_exceeded",
        "message": (
            "当前会话模型已回复 100 轮，达到上限。Codex 请输入 /compact 压缩上下文后继续，"
            "或输入 /new 新开会话；其他客户端请新建对话。"
            "This conversation has reached 100 model turns. Run /compact to continue "
            "with a summarized context, or /new to start a new session."
        ),
        "type": "invalid_request_error",
    }
}


def _build_chat_history(turns: int) -> list[dict]:
    messages = [{"role": "system", "content": "Aturan sistem"}]
    for idx in range(turns):
        messages.append({"role": "user", "content": f"Pesan user {idx}"})
        call_id = f"call_{idx}"
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"n": idx}),
                        },
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": f"Hasil tool {idx}",
            }
        )
        messages.append({"role": "assistant", "content": f"Jawaban {idx}"})
    return messages


def _build_responses_items(count: int) -> list[dict]:
    items = []
    for idx in range(count):
        items.append(
            {
                "role": "user" if idx % 2 == 0 else "assistant",
                "content": [
                    {
                        "type": "input_text" if idx % 2 == 0 else "output_text",
                        "text": f"Item ke-{idx}",
                    }
                ],
            }
        )
    return items


class CompactionTests(GatewayTestCase):
    def _with_fold_mode(self):
        return patch.object(
            self.gateway_server,
            "gateway_config",
            replace(self.gateway_server.gateway_config, input_compact_mode="fold"),
        )

    def test_36_chat_120_messages_compacted_preserving_context_and_tool_pairs(self):
        messages = _build_chat_history(30)  # 1 system + 30*4 = 121 messages
        self.upstream.fixture["responses_payload"] = {
            "id": "resp_compact",
            "output": [],
            "usage": {},
        }
        with self._with_fold_mode():
            status, _, _ = self.post_chat(
                {"model": "gpt-6.1-sol", "messages": messages}
            )
        self.assertEqual(status, 200)

        sent = json.loads(self.upstream.requests[-1]["body"].decode("utf-8"))
        self.assertEqual(sent["instructions"], "Aturan sistem")
        self.assertLessEqual(len(sent["input"]), 90)
        self.assertEqual(sent["input"][0]["role"], "user")
        folded_text = sent["input"][0]["content"][0]["text"]
        self.assertIn("Pesan user 0", folded_text)
        self.assertIn("Hasil tool 0", folded_text)

        # Pastikan tidak ada function_call_output yatim di tail
        seen_calls = set()
        for item in sent["input"][1:]:
            if item.get("type") == "function_call":
                seen_calls.add(item["call_id"])
            elif item.get("type") == "function_call_output":
                self.assertIn(item["call_id"], seen_calls)

    def test_37_responses_passthrough_compacts_over_limit(self):
        items = _build_responses_items(115)
        self.upstream.fixture["responses_payload"] = {
            "id": "resp_passthrough_compact",
            "output": [],
            "usage": {},
        }
        with self._with_fold_mode():
            status, _, _ = self.request(
                "POST",
                "/v1/responses",
                {
                    "model": "gpt-6.1-sol",
                    "input": items,
                    "tools": [{"type": "function", "name": "ls"}],
                },
            )
        self.assertEqual(status, 200)
        sent = json.loads(self.upstream.requests[-1]["body"].decode("utf-8"))
        self.assertLessEqual(len(sent["input"]), 90)
        self.assertIn("Item ke-0", sent["input"][0]["content"][0]["text"])
        self.assertEqual(sent["input"][-1]["content"][0]["text"], "Item ke-114")

    def test_38_bucket_stability_and_modes_and_tool_clamp(self):
        items_91 = _build_responses_items(91)
        items_92 = _build_responses_items(92)
        compacted_91, folded_91 = compact_input_items(items_91, max_items=90, mode="fold")
        compacted_92, folded_92 = compact_input_items(items_92, max_items=90, mode="fold")
        self.assertGreater(folded_91, 0)
        self.assertEqual(folded_91, folded_92)
        self.assertEqual(compacted_91[0], compacted_92[0])

        dropped, dropped_count = compact_input_items(items_91, max_items=90, mode="drop")
        self.assertGreater(dropped_count, 0)
        self.assertLessEqual(len(dropped), 90)
        self.assertNotIn("Earlier conversation history", json.dumps(dropped))

        paired_items = [
            {"type": "function_call", "call_id": f"c{i}", "name": "tool", "arguments": "{}"}
            for i in range(8)
        ] + [
            {"type": "function_call_output", "call_id": f"c{i}", "output": "ok"}
            for i in range(8)
        ]
        dropped_pairs, _ = compact_input_items(
            paired_items, max_items=8, mode="drop"
        )
        self.assertTrue(dropped_pairs)
        self.assertEqual(
            sum(item.get("type") == "function_call_output" for item in dropped_pairs),
            0,
        )

        untouched, off_count = compact_input_items(items_91, max_items=90, mode="off")
        self.assertEqual(off_count, 0)
        self.assertEqual(len(untouched), 91)

        huge_tool = [
            {"type": "function_call", "call_id": "c1", "name": "cat", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "A" * 500 + "Z" * 500},
            *_build_responses_items(10),
        ]
        clamped, _ = compact_input_items(huge_tool, max_items=8, mode="fold", tool_max_chars=100)
        folded_str = clamped[0]["content"][0]["text"]
        self.assertIn("truncated", folded_str)
        self.assertIn("A" * 50, folded_str)
        self.assertIn("Z" * 50, folded_str)

    def test_39_reactive_400_retry_compacts_tighter(self):
        seen_lengths = []

        class StrictLimitHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                items = payload.get("input", [])
                seen_lengths.append(len(items))
                if len(items) > 50:
                    body = json.dumps(TURN_LIMIT_ERROR).encode("utf-8")
                    status = 400
                else:
                    body = json.dumps(
                        {"id": "resp_ok", "output": [], "usage": {}}
                    ).encode("utf-8")
                    status = 200
                self.close_connection = True
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

        strict_upstream = ThreadingHTTPServer(("127.0.0.1", 0), StrictLimitHandler)
        strict_thread = threading.Thread(target=strict_upstream.serve_forever, daemon=True)
        strict_thread.start()
        host, port = strict_upstream.server_address
        config = create_config(
            api_key=UPSTREAM_KEY,
            base_url=f"http://{host}:{port}",
            user_agent=DEFAULT_USER_AGENT,
            gateway_api_key=GATEWAY_KEY,
            keys_file=self.keys_path,
            max_input_items=90,
            input_compact_mode="fold",
        )
        server = create_server(config, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            status, _ = self.request_port(
                server.server_address[1],
                "POST",
                "/v1/responses",
                {"model": "gpt-6.1-sol", "input": _build_responses_items(80)},
                authorization=GATEWAY_KEY,
            )
            self.assertEqual(status, 200)
            self.assertEqual(len(seen_lengths), 2)
            self.assertEqual(seen_lengths[0], 80)
            self.assertLessEqual(seen_lengths[1], 40)
            self.assertTrue(
                is_input_limit_error(400, "session_turn_limit_exceeded", "")
            )
            self.assertTrue(
                is_input_limit_error(
                    400,
                    "other_code",
                    "This conversation has reached 100 model turns.",
                )
            )
            self.assertTrue(
                is_input_limit_error(
                    400,
                    "other_code",
                    "当前会话模型已回复 100 轮，达到上限。",
                )
            )
            self.assertFalse(
                is_input_limit_error(
                    400,
                    "invalid_request_error",
                    "input length exceeds maximum 100 messages",
                )
            )
            self.assertFalse(
                is_input_limit_error(500, "session_turn_limit_exceeded", "model turns")
            )
        finally:
            self.stop_admin_server(server, thread)
            strict_upstream.shutdown()
            strict_upstream.server_close()
            strict_thread.join(timeout=2)

    def test_48_plain_chat_not_compacted_proactively_but_retries_on_turn_limit(self):
        self.assertFalse(is_agent_payload({"input": _build_responses_items(10)}))
        self.assertTrue(
            is_agent_payload(
                {"input": _build_responses_items(10), "tools": [{"type": "function"}]}
            )
        )
        self.assertTrue(
            is_agent_payload(
                {"input": [{"type": "function_call", "call_id": "c1", "name": "ls"}]}
            )
        )

        # Tanpa tools/function_call: tidak dilipat proaktif
        self.upstream.fixture["responses_payload"] = {
            "id": "resp_plain",
            "output": [],
            "usage": {},
        }
        plain_messages = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"Msg {i}"}
            for i in range(115)
        ]
        status, _, _ = self.post_chat(
            {"model": "gpt-6.1-sol", "messages": plain_messages}
        )
        self.assertEqual(status, 200)
        sent = json.loads(self.upstream.requests[-1]["body"].decode("utf-8"))
        self.assertEqual(len(sent["input"]), 115)

        # Namun jika upstream membalas TURN_LIMIT_ERROR, gateway retry 1x
        seen_lengths = []

        class TurnLimitHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                items = json.loads(raw.decode("utf-8")).get("input", [])
                seen_lengths.append(len(items))
                if len(items) > 100:
                    status_code = 400
                    body = json.dumps(TURN_LIMIT_ERROR).encode("utf-8")
                else:
                    status_code = 200
                    body = json.dumps(
                        {"id": "resp_retry_ok", "output": [], "usage": {}}
                    ).encode("utf-8")
                self.close_connection = True
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

        up = ThreadingHTTPServer(("127.0.0.1", 0), TurnLimitHandler)
        up_thread = threading.Thread(target=up.serve_forever, daemon=True)
        up_thread.start()
        host, port = up.server_address
        config = create_config(
            api_key=UPSTREAM_KEY,
            base_url=f"http://{host}:{port}",
            user_agent=DEFAULT_USER_AGENT,
            gateway_api_key=GATEWAY_KEY,
            keys_file=self.keys_path,
            max_input_items=90,
            input_compact_mode="fold",
        )
        server = create_server(config, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            status, _ = self.request_port(
                server.server_address[1],
                "POST",
                "/v1/chat/completions",
                {"model": "gpt-6.1-sol", "messages": plain_messages},
                authorization=GATEWAY_KEY,
            )
            self.assertEqual(status, 200)
            self.assertEqual(len(seen_lengths), 2)
            self.assertEqual(seen_lengths[0], 115)
            self.assertLessEqual(seen_lengths[1], 90)
        finally:
            self.stop_admin_server(server, thread)
            up.shutdown()
            up.server_close()
            up_thread.join(timeout=2)

    def test_49_unrelated_400_with_length_and_input_does_not_retry(self):
        seen_lengths = []

        class Unrelated400Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                items = json.loads(raw.decode("utf-8")).get("input", [])
                seen_lengths.append(len(items))
                body = json.dumps(
                    {
                        "error": {
                            "code": "invalid_request_error",
                            "message": "input length exceeds 100 characters",
                        }
                    }
                ).encode("utf-8")
                self.close_connection = True
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

        up = ThreadingHTTPServer(("127.0.0.1", 0), Unrelated400Handler)
        up_thread = threading.Thread(target=up.serve_forever, daemon=True)
        up_thread.start()
        host, port = up.server_address
        config = create_config(
            api_key=UPSTREAM_KEY,
            base_url=f"http://{host}:{port}",
            user_agent=DEFAULT_USER_AGENT,
            gateway_api_key=GATEWAY_KEY,
            keys_file=self.keys_path,
        )
        server = create_server(config, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            status, _ = self.request_port(
                server.server_address[1],
                "POST",
                "/v1/responses",
                {"model": "gpt-6.1-sol", "input": _build_responses_items(80)},
                authorization=GATEWAY_KEY,
            )
            self.assertEqual(status, 400)
            self.assertEqual(seen_lengths, [80])
        finally:
            self.stop_admin_server(server, thread)
            up.shutdown()
            up.server_close()
            up_thread.join(timeout=2)

    def test_51_diagnostic_logs_compact_failover_and_stream_incomplete(self):
        # 1) Proactive compaction log + stream done_without_completed log
        self.upstream.fixture["responses_content_type"] = "text/event-stream"
        self.upstream.fixture["responses_events"] = [
            {
                "type": "response.output_text.delta",
                "data": {"type": "response.output_text.delta", "delta": "Hi"},
            }
        ]
        buf = io.StringIO()
        with self._with_fold_mode(), patch("sys.stderr", buf):
            status, _, _ = self.post_chat(
                {
                    "model": "gpt-6.1-sol",
                    "messages": _build_chat_history(30),
                    "stream": True,
                }
            )
        self.assertEqual(status, 200)
        logs = buf.getvalue()
        self.assertIn("COMPACT proactive /v1/chat/completions ", logs)
        self.assertIn("folded=", logs)
        self.assertIn(
            "STREAM_INCOMPLETE /v1/chat/completions reason=done_without_completed",
            logs,
        )
        self.assertNotIn(UPSTREAM_KEY, logs)
        self.assertNotIn(GATEWAY_KEY, logs)

        # 2) Failover log on 429
        class RateLimitOnceHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                auth = self.headers.get("Authorization", "")
                if auth == "Bearer secret-one":
                    status_code = 429
                    body = b'{"error":{"message":"rate limit","code":"rate_limit"}}'
                else:
                    status_code = 200
                    body = b'{"id":"resp_ok","output":[],"usage":{}}'
                self.close_connection = True
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

        up = ThreadingHTTPServer(("127.0.0.1", 0), RateLimitOnceHandler)
        up_thread = threading.Thread(target=up.serve_forever, daemon=True)
        up_thread.start()
        host, port = up.server_address
        config = create_config(
            api_key="",
            base_url=f"http://{host}:{port}",
            user_agent=DEFAULT_USER_AGENT,
            gateway_api_key=GATEWAY_KEY,
            keys_file=self.keys_path,
            admin_token="admin-secret-test",
        )
        server = create_server(config, port=0)
        server.keystore.add_group("diag", "Diag", "responses")
        server.keystore.add_key("diag", "secret-one", "k1")
        server.keystore.add_key("diag", "secret-two", "k2")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            buf2 = io.StringIO()
            with patch("sys.stderr", buf2):
                status, _ = self.request_port(
                    server.server_address[1],
                    "POST",
                    "/diag/v1/chat/completions",
                    {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "Hi"}]},
                    authorization=GATEWAY_KEY,
                )
            self.assertEqual(status, 200)
            failover_logs = buf2.getvalue()
            self.assertIn(
                "FAILOVER /diag/v1/chat/completions status=429 next=k2",
                failover_logs,
            )
            self.assertNotIn("secret-one", failover_logs)
            self.assertNotIn("secret-two", failover_logs)
        finally:
            self.stop_admin_server(server, thread)
            up.shutdown()
            up.server_close()
            up_thread.join(timeout=2)

    def test_56_compact_max_chars_summarizes_old_tool_outputs_first(self):
        items = [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "TUJUAN_AWAL_PENTING"}],
            },
            {
                "type": "function_call",
                "call_id": "call_big_1",
                "name": "read_file",
                "arguments": '{"path":"big1.txt"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_big_1",
                "output": "X" * 1500,
            },
            {
                "type": "function_call",
                "call_id": "call_big_2",
                "name": "read_file",
                "arguments": '{"path":"big2.txt"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_big_2",
                "output": "Y" * 1500,
            },
            {
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ANALISIS_AWAL_UTUH"}],
            },
            *_build_responses_items(10),
        ]
        compacted, folded = compact_input_items(
            items,
            max_items=8,
            mode="fold",
            tool_max_chars=4000,
            compact_max_chars=1200,
        )
        self.assertGreater(folded, 0)
        transcript = compacted[0]["content"][0]["text"]
        self.assertLessEqual(len(transcript), 1200)
        self.assertIn("TUJUAN_AWAL_PENTING", transcript)
        self.assertIn("ANALISIS_AWAL_UTUH", transcript)
        self.assertIn("omitted earlier output", transcript)

    def test_62_prune_old_tool_outputs_protects_recent_and_respects_reclaim_threshold(self):
        from xingchi_gateway.compaction import prune_old_tool_outputs

        items = [
            {"role": "user", "content": [{"type": "input_text", "text": "Mulai"}]},
            {"type": "function_call", "call_id": "call_old_1", "name": "read", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_old_1", "output": "A" * 3000},
            {"type": "function_call", "call_id": "call_old_2", "name": "read", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_old_2", "output": "B" * 3000},
            {"type": "function_call", "call_id": "call_new", "name": "read", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_new", "output": "C" * 1500},
        ]

        # Reclaim threshold terlalu tinggi -> tidak mengubah apa pun (menjaga prefix cache)
        unchanged, pruned0, saved0 = prune_old_tool_outputs(
            items, protect_chars=2000, min_reclaim_chars=10000
        )
        self.assertEqual(pruned0, 0)
        self.assertEqual(saved0, 0)
        self.assertEqual(unchanged, items)

        # Threshold terpenuhi -> 2 output lama di-mask, output terbaru tetap utuh
        pruned_items, pruned_count, saved_chars = prune_old_tool_outputs(
            items, protect_chars=1500, min_reclaim_chars=4000
        )
        self.assertEqual(pruned_count, 2)
        self.assertGreater(saved_chars, 5000)
        self.assertEqual(pruned_items[2]["call_id"], "call_old_1")
        self.assertIn("Pruned earlier tool output", pruned_items[2]["output"])
        self.assertIn("Pruned earlier tool output", pruned_items[4]["output"])
        self.assertEqual(pruned_items[6]["output"], "C" * 1500)

    def test_72_incremental_chunked_folding_preserves_earlier_blocks(self):
        items = _build_responses_items(220)
        c95, folded95 = compact_input_items(items[:95], max_items=90, mode="fold")
        c125, folded125 = compact_input_items(items[:125], max_items=90, mode="fold")
        self.assertGreater(folded95, 0)
        self.assertGreater(folded125, folded95)
        self.assertEqual(c125[0], c95[0])
        self.assertLessEqual(len(c125), 90)
        self.assertEqual(c125[-1], items[124])
        self.assertIn("Item ke-30", c125[1]["content"][0]["text"])

        # Sesi 220 item tetap di bawah max_items dan budget total folded chars
        c220, _ = compact_input_items(
            items, max_items=90, mode="fold", compact_max_chars=12000
        )
        self.assertLessEqual(len(c220), 90)
        self.assertEqual(c220[-1], items[219])
        summary_chars = sum(
            len(it["content"][0]["text"])
            for it in c220
            if isinstance(it, dict)
            and it.get("role") == "user"
            and isinstance(it.get("content"), list)
            and it["content"]
            and "Earlier conversation history" in it["content"][0].get("text", "")
        )
        self.assertLessEqual(summary_chars, 12000)

    def test_73_fold_mode_moves_orphan_outputs_into_summary_when_cut_hits_end(self):
        items = [
            {"role": "user", "content": [{"type": "input_text", "text": "Awal"}]},
            {"type": "function_call", "call_id": "call_span", "name": "ls", "arguments": "{}"},
            *[
                {"type": "function_call_output", "call_id": "call_span", "output": f"out {i}"}
                for i in range(10)
            ],
        ]
        compacted, folded = compact_input_items(items, max_items=8, mode="fold")
        self.assertEqual(folded, len(items))
        self.assertEqual(len(compacted), 1)
        transcript = compacted[0]["content"][0]["text"]
        self.assertIn("out 0", transcript)
        self.assertIn("out 9", transcript)
        self._assert_no_orphan_outputs(compacted)

    def test_74_char_budget_protects_first_entry_and_trims_reasoning_first(self):
        goal = "TUJUAN_UTAMA_" + ("x" * 1000)
        items = [
            {"role": "user", "content": [{"type": "input_text", "text": goal}]},
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "REASONING_LAMA_" + ("r" * 1200)}],
            },
            *_build_responses_items(10),
        ]
        compacted, _ = compact_input_items(
            items, max_items=8, mode="fold", compact_max_chars=1800
        )
        transcript = compacted[0]["content"][0]["text"]
        self.assertLessEqual(len(transcript), 1800)
        self.assertIn(goal, transcript)
        self.assertNotIn("r" * 800, transcript)

    def test_79_auto_prune_respects_trigger_chars_and_locks_bucket_prefix(self):
        from xingchi_gateway.compaction import prune_old_tool_outputs

        def _make_tool_seq(n_pairs: int, size: int = 2000):
            seq = [{"role": "user", "content": [{"type": "input_text", "text": "Start"}]}]
            for i in range(n_pairs):
                seq.append(
                    {"type": "function_call", "call_id": f"c_{i}", "name": "read", "arguments": "{}"}
                )
                seq.append(
                    {"type": "function_call_output", "call_id": f"c_{i}", "output": chr(65 + (i % 26)) * size}
                )
            return seq

        # Di bawah trigger_chars -> tidak prune sama sekali (prefix 100% utuh)
        small = _make_tool_seq(6, size=2000)
        out_small, cnt_small, saved_small = prune_old_tool_outputs(
            small, protect_chars=2000, min_reclaim_chars=1000, trigger_chars=50000, bucket_size=4
        )
        self.assertEqual(cnt_small, 0)
        self.assertEqual(saved_small, 0)
        self.assertEqual(out_small, small)

        # Di atas trigger_chars dengan bucket_size=4:
        # Menambah 1 tool output baru (6 -> 7 pair) tidak menggeser prefix yang sudah di-prune!
        seq6 = _make_tool_seq(6, size=2000)
        seq7 = _make_tool_seq(7, size=2000)
        p6, c6, _ = prune_old_tool_outputs(
            seq6, protect_chars=3000, min_reclaim_chars=1000, trigger_chars=10000, bucket_size=4
        )
        p7, c7, _ = prune_old_tool_outputs(
            seq7, protect_chars=3000, min_reclaim_chars=1000, trigger_chars=10000, bucket_size=4
        )
        self.assertGreater(c6, 0)
        self.assertEqual(c6, c7)
        self.assertEqual(p6, p7[: len(p6)])

    def test_89_default_compaction_mode_is_off(self):
        cfg = create_config(api_key=UPSTREAM_KEY, keys_file=self.keys_path)
        self.assertEqual(cfg.input_compact_mode, "off")
        messages = _build_chat_history(30)  # 120 translated items
        self.upstream.fixture["responses_payload"] = {
            "id": "resp_unmodified",
            "output": [],
            "usage": {},
        }
        status, _, _ = self.post_chat(
            {"model": "gpt-6.1-sol", "messages": messages}
        )
        self.assertEqual(status, 200)
        sent = json.loads(self.upstream.requests[-1]["body"].decode("utf-8"))
        self.assertEqual(len(sent["input"]), 120)

    def _assert_no_orphan_outputs(self, items):
        tail_call_ids = {
            item.get("call_id")
            for item in items
            if isinstance(item, dict)
            and item.get("type") == "function_call"
            and isinstance(item.get("call_id"), str)
            and item.get("call_id")
        }
        for item in items:
            if isinstance(item, dict) and item.get("type") == "function_call_output":
                self.assertIn(item.get("call_id"), tail_call_ids)

    def test_93_orphan_outputs_removed_from_tail_in_fold_and_drop(self):
        items = [
            {"role": "user", "content": [{"type": "input_text", "text": "Awal"}]},
            {"type": "function_call", "call_id": "call_span", "name": "ls", "arguments": "{}"},
            *[
                {"type": "function_call_output", "call_id": "call_span", "output": f"out {i}"}
                for i in range(8)
            ],
            {"role": "user", "content": [{"type": "input_text", "text": "Tail"}]},
            {"type": "function_call_output", "call_id": "call_span", "output": "out 8"},
        ]
        folded_items, folded_count = compact_input_items(
            items, max_items=8, mode="fold"
        )
        self.assertEqual(folded_items[-1], items[10])
        self.assertEqual(folded_count, 11)
        self._assert_no_orphan_outputs(folded_items)
        self.assertIn("out 8", folded_items[0]["content"][0]["text"])

        dropped_items, dropped_count = compact_input_items(
            items, max_items=8, mode="drop"
        )
        self.assertEqual(dropped_items, [items[10]])
        self.assertEqual(dropped_count, 11)
        self._assert_no_orphan_outputs(dropped_items)

    def test_94_fallback_cut_avoids_splitting_call_and_output(self):
        from xingchi_gateway.compaction import _fallback_cut

        items = [
            {"role": "user", "content": [{"type": "input_text", "text": "u"}]},
            {"type": "function_call", "call_id": "c1", "name": "ls", "arguments": "{}"},
            {"role": "user", "content": [{"type": "input_text", "text": "v"}]},
            {"type": "function_call_output", "call_id": "c1", "output": "x"},
            {"type": "function_call_output", "call_id": "c1", "output": "y"},
        ]
        self.assertEqual(_fallback_cut(items, target_cut=2, min_cut=1), 1)

    def test_95_compact_max_chars_enforced_for_small_budgets(self):
        items = [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "Tujuan " + "g" * 200}],
            },
            *[
                {
                    "role": "user" if i % 2 == 0 else "assistant",
                    "content": [
                        {
                            "type": "input_text" if i % 2 == 0 else "output_text",
                            "text": "Isi " + "x" * 300,
                        }
                    ],
                }
                for i in range(12)
            ],
        ]
        for budget in (80, 500):
            compacted, folded = compact_input_items(
                items, max_items=8, mode="fold", compact_max_chars=budget
            )
            self.assertGreater(folded, 0)
            transcript = compacted[0]["content"][0]["text"]
            self.assertLessEqual(len(transcript), budget)

        many = [
            {
                "role": "user" if i % 2 == 0 else "assistant",
                "content": [
                    {
                        "type": "input_text" if i % 2 == 0 else "output_text",
                        "text": f"Item {i} " + "y" * 200,
                    }
                ],
            }
            for i in range(120)
        ]
        compacted_many, _ = compact_input_items(
            many, max_items=90, mode="fold", compact_max_chars=300
        )
        summary_chars = sum(
            len(item["content"][0]["text"])
            for item in compacted_many
            if isinstance(item, dict)
            and item.get("role") == "user"
            and isinstance(item.get("content"), list)
            and item["content"]
            and "Earlier conversation history" in item["content"][0].get("text", "")
        )
        self.assertGreater(summary_chars, 0)
        self.assertLessEqual(summary_chars, 300)

    def test_96_config_rejects_non_finite_timeout(self):
        for bad_timeout in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                create_config(
                    api_key=UPSTREAM_KEY,
                    keys_file=self.keys_path,
                    upstream_timeout=bad_timeout,
                )
