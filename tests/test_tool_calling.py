"""Tes regresi tool calling: streaming recovery, finish_reason, dan sanitasi pair."""

import json

from xingchi_gateway.translate import (
    ChatStreamState,
    sanitize_tool_pairs,
    stream_closed_chunk,
    stream_done_chunk,
    translate_chat_request,
)

from .helpers import GatewayTestCase


class ToolCallingTests(GatewayTestCase):
    def test_52_stream_recovers_args_from_done_and_output_index(self):
        self.upstream.fixture["responses_content_type"] = "text/event-stream"
        self.upstream.fixture["responses_events"] = [
            {
                "type": "response.output_item.added",
                "data": {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "id": "fc_1",
                        "call_id": "call_1",
                        "type": "function_call",
                        "name": "read_file",
                        "arguments": "",
                    },
                },
            },
            # Delta tanpa item_id, hanya output_index -> harus masuk ke index 0
            {
                "type": "response.function_call_arguments.delta",
                "data": {
                    "type": "response.function_call_arguments.delta",
                    "output_index": 0,
                    "delta": '{"path":',
                },
            },
            # .done membawa sisa suffix yang sempat hilang
            {
                "type": "response.function_call_arguments.done",
                "data": {
                    "type": "response.function_call_arguments.done",
                    "output_index": 0,
                    "arguments": '{"path":"a.py"}',
                },
            },
            # Tool kedua baru muncul di output_item.done tanpa .delta
            {
                "type": "response.output_item.done",
                "data": {
                    "type": "response.output_item.done",
                    "output_index": 1,
                    "item": {
                        "id": "fc_2",
                        "call_id": "call_2",
                        "type": "function_call",
                        "name": "list_dir",
                        "arguments": "",
                    },
                },
            },
            {
                "type": "response.completed",
                "data": {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_tc",
                        "created_at": 1710000100,
                        "model": "gpt-6.1-sol",
                        "status": "completed",
                        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                    },
                },
            },
        ]

        status, _, body = self.post_chat(
            {
                "model": "gpt-6.1-sol",
                "messages": [{"role": "user", "content": "Cek file"}],
                "stream": True,
            }
        )
        self.assertEqual(status, 200)
        chunks, done = self.parse_sse(body)
        self.assertTrue(done)

        args_by_idx = {}
        names_by_idx = {}
        for chunk in chunks:
            for tc in chunk["choices"][0]["delta"].get("tool_calls", []):
                idx = tc["index"]
                fn = tc.get("function", {})
                if fn.get("name"):
                    names_by_idx[idx] = fn["name"]
                args_by_idx[idx] = args_by_idx.get(idx, "") + fn.get("arguments", "")

        self.assertEqual(names_by_idx, {0: "read_file", 1: "list_dir"})
        self.assertEqual(json.loads(args_by_idx[0]), {"path": "a.py"})
        self.assertEqual(json.loads(args_by_idx[1]), {})
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_53_stream_done_and_eof_keep_tool_calls_finish_reason(self):
        state = ChatStreamState("gpt-6.1-sol")
        state.translate_event(
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "item": {
                    "id": "fc_x",
                    "call_id": "call_x",
                    "type": "function_call",
                    "name": "ping",
                    "arguments": "",
                },
            },
        )
        self.assertEqual(stream_done_chunk(state)["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(stream_closed_chunk(state)["choices"][0]["finish_reason"], "tool_calls")

        # Stream upstream mengirim [DONE] tanpa response.completed
        self.upstream.fixture["responses_content_type"] = "text/event-stream"
        self.upstream.fixture["responses_events"] = [
            {
                "type": "response.output_item.added",
                "data": {
                    "type": "response.output_item.added",
                    "item": {
                        "id": "fc_only",
                        "call_id": "call_only",
                        "type": "function_call",
                        "name": "ping",
                        "arguments": "",
                    },
                },
            }
        ]
        status, _, body = self.post_chat(
            {
                "model": "gpt-6.1-sol",
                "messages": [{"role": "user", "content": "Ping"}],
                "stream": True,
            }
        )
        self.assertEqual(status, 200)
        chunks, done = self.parse_sse(body)
        self.assertTrue(done)
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")
        all_args = "".join(
            tc["function"].get("arguments", "")
            for c in chunks
            for tc in c["choices"][0]["delta"].get("tool_calls", [])
        )
        self.assertEqual(json.loads(all_args), {})

    def test_54_sanitize_tool_pairs_and_null_tool_fields(self):
        items = [
            {"type": "function_call_output", "call_id": "orphan_1", "output": "stale"},
            {"type": "function_call", "call_id": "dangling_1", "name": "ls", "arguments": ""},
            {"type": "function_call", "call_id": "ok_1", "name": "cat", "arguments": '{"p":"x"}'},
            {"type": "function_call_output", "call_id": "ok_1", "output": "isi"},
        ]
        cleaned = sanitize_tool_pairs(items)
        self.assertEqual(cleaned[0]["role"], "user")
        self.assertIn("orphan_1", cleaned[0]["content"][0]["text"])
        self.assertEqual(cleaned[1]["type"], "function_call")
        self.assertEqual(cleaned[1]["arguments"], "{}")
        self.assertEqual(cleaned[2]["type"], "function_call_output")
        self.assertEqual(cleaned[2]["call_id"], "dangling_1")
        self.assertEqual(cleaned[3]["call_id"], "ok_1")
        self.assertEqual(cleaned[4]["call_id"], "ok_1")

        translated = translate_chat_request(
            {
                "model": "gpt-6.1-sol",
                "messages": [{"role": "user", "content": "Hi"}],
                "tools": [{"type": "function", "function": {"name": "ping"}}],
            }
        )
        self.assertEqual(translated["tools"], [{"type": "function", "name": "ping"}])

    def test_101_sanitize_duplicate_call_id_pairs_one_to_one(self):
        from xingchi_gateway.translate import sanitize_tool_pairs_checked

        items = [
            {"type": "function_call", "call_id": "dup", "name": "ls", "arguments": "{}"},
            {"type": "function_call", "call_id": "dup", "name": "ls", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "dup", "output": "one"},
        ]
        cleaned, changed = sanitize_tool_pairs_checked(items)
        self.assertTrue(changed)
        calls = [i for i in cleaned if i.get("type") == "function_call"]
        outputs = [i for i in cleaned if i.get("type") == "function_call_output"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs[0]["output"], "one")

        only_output = [
            {"type": "function_call", "call_id": "solo", "name": "ls", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "solo", "output": "a"},
            {"type": "function_call_output", "call_id": "solo", "output": "b"},
        ]
        cleaned_solo, changed_solo = sanitize_tool_pairs_checked(only_output)
        self.assertTrue(changed_solo)
        outputs_solo = [
            i for i in cleaned_solo if i.get("type") == "function_call_output"
        ]
        self.assertEqual(len(outputs_solo), 1)
        self.assertEqual(outputs_solo[0]["output"], "a")
        self.assertEqual(len(cleaned_solo), 2)

        valid = [
            {"type": "function_call", "call_id": "ok", "name": "ls", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "ok", "output": "fine"},
        ]
        self.assertEqual(sanitize_tool_pairs_checked(valid), (valid, False))
