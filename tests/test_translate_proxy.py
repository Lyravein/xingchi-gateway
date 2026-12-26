"""Tes terjemahan Chat/Responses dan proxy dasar (tes 1..10)."""

import http.client
import json
import threading

from xingchi_gateway.config import DEFAULT_USER_AGENT, create_config
from xingchi_gateway.translate import DEFAULT_INSTRUCTIONS
from xingchi_gateway.server import create_server

from .helpers import (
    GATEWAY_KEY,
    UPSTREAM_KEY,
    GatewayTestCase,
)


class TranslateProxyTests(GatewayTestCase):
    def test_1_chat_request_translation(self):
        chat_request = {
            "model": "gpt-6.1-sol",
            "messages": [
                {"role": "system", "content": "Aturan satu"},
                {"role": "developer", "content": "Aturan dua"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Cuaca "},
                        {"type": "image_url", "image_url": {"url": "ignored"}},
                        {"type": "text", "text": "Tokyo"},
                    ],
                },
                {"role": "assistant", "content": "Saya cek dulu."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_weather",
                            "type": "function",
                            "function": {
                                "name": "weather",
                                "arguments": '{"city":"Tokyo"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_weather",
                    "content": "Hujan",
                },
            ],
            "max_tokens": 321,
            "temperature": 0.25,
            "top_p": 0.75,
            "tool_choice": "auto",
            "parallel_tool_calls": True,
            "stream": False,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "description": "Cek cuaca",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                        },
                        "strict": True,
                    },
                }
            ],
        }

        self.upstream.fixture["responses_payload"] = {
            "id": "resp_fixture",
            "output": [],
            "usage": {},
        }
        status, _, _ = self.post_chat(chat_request)
        self.assertEqual(status, 200)

        upstream_request = self.upstream.requests[-1]
        encoded_body = upstream_request["body"]
        translated = json.loads(encoded_body.decode("utf-8"))

        self.assertEqual(upstream_request["method"], "POST")
        self.assertEqual(upstream_request["path"], "/v1/responses")
        self.assertEqual(
            translated["instructions"], "Aturan satu\n\nAturan dua"
        )
        self.assertEqual(
            translated["input"],
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Cuaca Tokyo"}
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "Saya cek dulu."}
                    ],
                },
                {
                    "type": "function_call",
                    "call_id": "call_weather",
                    "name": "weather",
                    "arguments": '{"city":"Tokyo"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_weather",
                    "output": "Hujan",
                },
            ],
        )
        self.assertEqual(translated["max_output_tokens"], 321)
        self.assertEqual(translated["temperature"], 0.25)
        self.assertEqual(translated["top_p"], 0.75)
        self.assertEqual(translated["tool_choice"], "auto")
        self.assertIs(translated["parallel_tool_calls"], True)
        self.assertIs(translated["stream"], False)
        self.assertEqual(
            translated["tools"],
            [
                {
                    "type": "function",
                    "name": "weather",
                    "description": "Cek cuaca",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                    "strict": True,
                }
            ],
        )

    def test_non_string_chat_model_returns_400_and_records_trace_error(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            stats_path = os.path.join(directory, "stats.jsonl")
            server, thread = self.start_server(stats_file=stats_path)
            try:
                status, body = self.request_port(
                    server.server_address[1],
                    "POST",
                    "/v1/chat/completions",
                    {"model": {"invalid": True}, "messages": []},
                    authorization=GATEWAY_KEY,
                )
                self.assertEqual(status, 400)
                self.assertIn(b"model must be a string", body)
            finally:
                self.stop_admin_server(server, thread)

            with open(stats_path, "r", encoding="utf-8") as handle:
                entry = json.loads(handle.readline())
            self.assertEqual(entry["status"], 400)
            self.assertIn("model must be a string", entry["error"])

    def test_2_upstream_headers(self):
        self.upstream.fixture["responses_payload"] = {
            "id": "resp_headers",
            "output": [],
            "usage": {},
        }
        status, _, _ = self.post_chat(
            {
                "model": "gpt-6.1-sol",
                "messages": [{"role": "user", "content": "Hai"}],
            }
        )
        self.assertEqual(status, 200)

        headers = self.upstream.requests[-1]["headers"]
        self.assertEqual(
            headers.get("Authorization"), f"Bearer {UPSTREAM_KEY}"
        )
        self.assertEqual(headers.get("Content-Type"), "application/json")
        self.assertEqual(
            headers.get("User-Agent"), DEFAULT_USER_AGENT
        )
        self.assertEqual(headers.get("originator"), "codex_cli_rs")
        self.assertEqual(headers.get("Accept"), "application/json")
        self.assertEqual(headers.get("OpenAI-Beta"), "responses=experimental")

    def test_streaming_upstream_accept_header(self):
        self.upstream.fixture["responses_content_type"] = "text/event-stream"
        self.upstream.fixture["responses_events"] = [
            {
                "type": "response.completed",
                "data": {
                    "response": {
                        "id": "resp_stream_headers",
                        "output": [],
                        "usage": {},
                    }
                },
            }
        ]
        status, _, _ = self.post_chat(
            {
                "model": "gpt-6.1-sol",
                "stream": True,
                "messages": [{"role": "user", "content": "Hello"}],
            }
        )
        self.assertEqual(status, 200)
        headers = self.upstream.requests[-1]["headers"]
        self.assertEqual(headers.get("Accept"), "text/event-stream")

    def test_disabled_openai_beta_header(self):
        config = create_config(
            api_key=UPSTREAM_KEY,
            base_url=self.base_url,
            openai_beta="off",
        )
        from xingchi_gateway.upstream import upstream_headers

        headers = upstream_headers(config)
        self.assertNotIn("OpenAI-Beta", headers)

    def test_invalid_configured_header_values_fall_back_to_defaults(self):
        from xingchi_gateway.config import DEFAULT_OPENAI_BETA, DEFAULT_ORIGINATOR
        from xingchi_gateway.upstream import upstream_headers

        invalid_values = ("bad\r\nvalue", "bad\n value", "bad\x00value", "bad€value", "\x01")
        for value in invalid_values:
            with self.subTest(value=value, header="User-Agent"):
                config = create_config(
                    api_key=UPSTREAM_KEY, user_agent=value, originator=DEFAULT_ORIGINATOR
                )
                headers = upstream_headers(config)
                self.assertTrue(all(ord(ch) >= 0x20 and ord(ch) != 0x7f and ord(ch) <= 0xff for ch in headers["User-Agent"]))
                self.assertNotIn(value, headers["User-Agent"])

            with self.subTest(value=value, header="originator/openai_beta"):
                config = create_config(
                    api_key=UPSTREAM_KEY, originator=value, openai_beta=value
                )
                headers = upstream_headers(config)
                self.assertEqual(headers["originator"], DEFAULT_ORIGINATOR)
                self.assertEqual(headers["OpenAI-Beta"], DEFAULT_OPENAI_BETA)

    def test_empty_originator_and_openai_beta_environment_values(self):
        import os
        from unittest.mock import patch

        from xingchi_gateway.config import config_from_env
        from xingchi_gateway.upstream import upstream_headers

        with patch.dict(
            os.environ,
            {
                "XINGCHI_API_KEY": UPSTREAM_KEY,
                "XINGCHI_ORIGINATOR": "",
                "XINGCHI_OPENAI_BETA": "",
            },
            clear=True,
        ):
            config = config_from_env()
        self.assertEqual(config.originator, "codex_cli_rs")
        self.assertEqual(config.openai_beta, "")
        headers = upstream_headers(config)
        self.assertEqual(headers["originator"], "codex_cli_rs")
        self.assertNotIn("OpenAI-Beta", headers)

        config = create_config(api_key=UPSTREAM_KEY, originator="")
        self.assertEqual(config.originator, "codex_cli_rs")

    def test_invalid_user_agent_environment_and_terminal_fallbacks(self):
        import os
        from unittest.mock import patch

        from xingchi_gateway import config
        from xingchi_gateway.config import default_codex_user_agent

        invalid_values = ("bad\r\nvalue", "\n ", "bad\x00value", "€", "\x01")
        for value in invalid_values:
            with self.subTest(value=value, source="XINGCHI_USER_AGENT"):
                env = dict(os.environ, XINGCHI_USER_AGENT=value)
                with patch.object(config.os, "environ", env):
                    user_agent = create_config(api_key=UPSTREAM_KEY).user_agent
                self.assertEqual(user_agent, default_codex_user_agent())
                self.assertTrue(all(0x20 <= ord(ch) <= 0xff and ord(ch) != 0x7f for ch in user_agent))

            with self.subTest(value=value, source="TERM_PROGRAM"):
                env = dict(os.environ, XINGCHI_USER_AGENT="", TERM_PROGRAM=value, TERM="")
                with patch.object(config.os, "environ", env):
                    user_agent = default_codex_user_agent()
                self.assertTrue(all(0x20 <= ord(ch) <= 0xff and ord(ch) != 0x7f for ch in user_agent))
                self.assertTrue(user_agent.endswith(" unknown"))

            with self.subTest(value=value, source="TERM"):
                env = dict(os.environ, XINGCHI_USER_AGENT="", TERM_PROGRAM="", TERM=value)
                with patch.object(config.os, "environ", env):
                    user_agent = create_config(api_key=UPSTREAM_KEY).user_agent
                self.assertTrue(user_agent.endswith(" unknown"))
                self.assertTrue(all(0x20 <= ord(ch) <= 0xff and ord(ch) != 0x7f for ch in user_agent))

    def test_3_text_response_usage_and_no_instructions(self):
        self.upstream.fixture["responses_payload"] = {
            "id": "resp_text",
            "object": "response",
            "created_at": 1710000001,
            "model": "gpt-6.1-sol",
            "instructions": "JANGAN_KIRIM_INI",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "instructions": "JANGAN_KIRIM_INI_DALAM_MESSAGE",
                    "content": [
                        {"type": "output_text", "text": "Halo "},
                        {"type": "output_text", "text": "dunia"},
                        {"type": "refusal", "refusal": "abaikan"},
                    ],
                }
            ],
            "usage": {
                "input_tokens": 18307,
                "output_tokens": 25,
                "total_tokens": 18332,
            },
        }

        status, _, response_body = self.post_chat(
            {
                "model": "gpt-6.1-sol",
                "messages": [{"role": "user", "content": "Halo"}],
            }
        )
        self.assertEqual(status, 200)
        payload = self.parse_json(response_body)
        self.assertEqual(payload["object"], "chat.completion")
        self.assertEqual(payload["id"], "resp_text")
        self.assertEqual(payload["created"], 1710000001)
        self.assertEqual(payload["model"], "gpt-6.1-sol")
        self.assertEqual(payload["choices"][0]["message"]["role"], "assistant")
        self.assertEqual(payload["choices"][0]["message"]["content"], "Halo dunia")
        self.assertEqual(payload["choices"][0]["finish_reason"], "stop")
        self.assertEqual(
            payload["usage"],
            {
                "prompt_tokens": 18307,
                "completion_tokens": 25,
                "total_tokens": 18332,
            },
        )
        self.assertNotIn("instructions", json.dumps(payload))
        self.assertNotIn("JANGAN_KIRIM_INI", json.dumps(payload))

    def test_4_function_call_response(self):
        self.upstream.fixture["responses_payload"] = {
            "id": "resp_tool",
            "created_at": 1710000002,
            "model": "gpt-6.1-sol",
            "output": [
                {
                    "type": "function_call",
                    "call_id": "call_weather",
                    "name": "weather",
                    "arguments": '{"city":"Tokyo"}',
                }
            ],
            "usage": {
                "input_tokens": 100,
                "output_tokens": 12,
                "total_tokens": 112,
            },
        }

        status, _, response_body = self.post_chat(
            {
                "messages": [{"role": "user", "content": "Cuaca Tokyo?"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "weather",
                            "parameters": {"type": "object"},
                        },
                    }
                ],
            }
        )
        self.assertEqual(status, 200)
        payload = self.parse_json(response_body)
        choice = payload["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(
            choice["message"]["tool_calls"],
            [
                {
                    "id": "call_weather",
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "arguments": '{"city":"Tokyo"}',
                    },
                }
            ],
        )

    def test_5_streaming_sse_chunk_order(self):
        self.upstream.fixture["responses_content_type"] = "text/event-stream"
        self.upstream.fixture["responses_status"] = 200
        self.upstream.fixture["responses_events"] = [
            {
                "type": "response.output_text.delta",
                "data": {
                    "type": "response.output_text.delta",
                    "delta": "Cek ",
                },
            },
            {
                "type": "response.output_item.added",
                "data": {
                    "type": "response.output_item.added",
                    "item": {
                        "id": "fc_item_1",
                        "call_id": "call_weather",
                        "type": "function_call",
                        "name": "weather",
                        "arguments": "",
                    },
                },
            },
            {
                "type": "response.function_call_arguments.delta",
                "data": {
                    "type": "response.function_call_arguments.delta",
                    "item_id": "fc_item_1",
                    "delta": '{"city":',
                },
            },
            {
                "type": "response.function_call_arguments.delta",
                "data": {
                    "type": "response.function_call_arguments.delta",
                    "item_id": "fc_item_1",
                    "delta": '"Tokyo"}',
                },
            },
            {
                "type": "response.completed",
                "data": {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_stream",
                        "created_at": 1710000003,
                        "model": "gpt-6.1-sol",
                        "status": "completed",
                        "usage": {
                            "input_tokens": 31,
                            "output_tokens": 9,
                            "total_tokens": 40,
                        },
                    },
                },
            },
        ]

        status, content_type, response_body = self.post_chat(
            {
                "model": "gpt-6.1-sol",
                "messages": [{"role": "user", "content": "Cuaca Tokyo"}],
                "stream": True,
            }
        )
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", content_type)
        chunks, done = self.parse_sse(response_body)

        self.assertTrue(done)
        self.assertEqual(
            chunks[0]["choices"][0]["delta"],
            {"role": "assistant", "content": "Cek "},
        )
        self.assertEqual(
            chunks[1]["choices"][0]["delta"]["tool_calls"],
            [
                {
                    "index": 0,
                    "id": "call_weather",
                    "type": "function",
                    "function": {"name": "weather", "arguments": ""},
                }
            ],
        )
        self.assertEqual(
            chunks[2]["choices"][0]["delta"]["tool_calls"][0]["function"][
                "arguments"
            ],
            '{"city":',
        )
        self.assertEqual(
            chunks[3]["choices"][0]["delta"]["tool_calls"][0]["function"][
                "arguments"
            ],
            '"Tokyo"}',
        )
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(
            chunks[-1]["usage"],
            {
                "prompt_tokens": 31,
                "completion_tokens": 9,
                "total_tokens": 40,
            },
        )

    def test_6_upstream_403_error_is_forwarded(self):
        self.upstream.fixture["responses_status"] = 403
        self.upstream.fixture["responses_payload"] = {
            "error": {
                "message": "This client is not allowed",
                "type": "forbidden",
                "code": "client_not_allowed",
            }
        }

        status, _, response_body = self.request(
            "POST",
            "/v1/responses",
            {"model": "gpt-6.1-sol", "input": "Hello"},
        )
        self.assertEqual(status, 403)
        payload = self.parse_json(response_body)
        self.assertEqual(
            payload["error"]["message"], "This client is not allowed"
        )
        self.assertEqual(payload["error"]["type"], "upstream_error")
        self.assertEqual(payload["error"]["code"], "client_not_allowed")

    def test_7_gateway_api_key_required(self):
        for gateway_key in (None, "wrong-key-bukan-asli"):
            with self.subTest(gateway_key=gateway_key):
                status, _, response_body = self.post_chat(
                    {
                        "messages": [{"role": "user", "content": "Hello"}],
                    },
                    gateway_key=gateway_key,
                )
                self.assertEqual(status, 401)
                payload = self.parse_json(response_body)
                self.assertEqual(payload["error"]["code"], "unauthorized")

    def test_8_get_models_success_and_fallback(self):
        status, _, response_body = self.request("GET", "/v1/models")
        self.assertEqual(status, 200)
        payload = self.parse_json(response_body)
        self.assertEqual(
            payload,
            {
                "object": "list",
                "data": [
                    {
                        "id": "gpt-6.1-sol",
                        "object": "model",
                        "owned_by": "xingchi",
                    }
                ],
            },
        )

        fallback_config = create_config(
            api_key=UPSTREAM_KEY,
            base_url="http://127.0.0.1:1",
            host="127.0.0.1",
            port=8789,
            upstream_timeout=0.2,
            gateway_api_key=GATEWAY_KEY,
        )
        fallback_server = create_server(fallback_config, port=0)
        fallback_thread = threading.Thread(
            target=fallback_server.serve_forever, daemon=True
        )
        fallback_thread.start()
        try:
            fallback_port = fallback_server.server_address[1]
            connection = http.client.HTTPConnection(
                "127.0.0.1", fallback_port, timeout=3
            )
            connection.request(
                "GET",
                "/v1/models",
                headers={"Authorization": f"Bearer {GATEWAY_KEY}"},
            )
            response = connection.getresponse()
            fallback_status = response.status
            fallback_body = response.read()
            connection.close()
            fallback_payload = json.loads(fallback_body.decode("utf-8"))
            self.assertEqual(fallback_status, 502)
            self.assertEqual(
                fallback_payload,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": "gpt-6.1-sol",
                            "object": "model",
                            "owned_by": "xingchi",
                        }
                    ],
                },
            )
        finally:
            fallback_server.shutdown()
            fallback_server.server_close()
            fallback_thread.join(timeout=2)

    def test_9_non_string_upstream_error_code_is_dropped(self):
        self.upstream.fixture["responses_status"] = 422
        self.upstream.fixture["responses_payload"] = {
            "error": {
                "message": "Kode error berbentuk objek",
                "code": {"kode": "aneh", "nomor": 7},
            }
        }

        status, _, response_body = self.request(
            "POST",
            "/v1/responses",
            {"model": "gpt-6.1-sol", "input": "Hello"},
        )
        self.assertEqual(status, 422)
        payload = self.parse_json(response_body)
        self.assertEqual(
            payload["error"]["message"], "Kode error berbentuk objek"
        )
        self.assertEqual(payload["error"]["type"], "upstream_error")
        self.assertNotIsInstance(payload["error"].get("code"), (dict, list, int))
        self.assertTrue(
            payload["error"].get("code") is None
            or isinstance(payload["error"]["code"], str)
        )

    def test_10_default_instructions_without_system_message(self):
        self.upstream.fixture["responses_payload"] = {
            "id": "resp_no_system",
            "output": [],
            "usage": {},
        }
        status, _, _ = self.post_chat(
            {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "Halo"}]}
        )
        self.assertEqual(status, 200)
        translated = json.loads(
            self.upstream.requests[-1]["body"].decode("utf-8")
        )
        self.assertEqual(translated["instructions"], DEFAULT_INSTRUCTIONS)
        self.assertEqual(translated["instructions"], "You are a helpful assistant.")

        self.post_chat(
            {
                "model": "gpt-6.1-sol",
                "messages": [
                    {"role": "system", "content": "Aturan khusus"},
                    {"role": "user", "content": "Halo"},
                ],
            }
        )
        translated = json.loads(
            self.upstream.requests[-1]["body"].decode("utf-8")
        )
        self.assertEqual(translated["instructions"], "Aturan khusus")

    def test_40_translation_tool_choice_image_reasoning_and_response_format(self):
        self.upstream.fixture["responses_payload"] = {
            "id": "resp_ext",
            "output": [],
            "usage": {},
        }
        status, _, _ = self.post_chat(
            {
                "model": "gpt-6.1-sol",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Lihat "},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "https://example.com/a.png",
                                    "detail": "high",
                                },
                            },
                        ],
                    }
                ],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "weather"},
                },
                "reasoning_effort": "high",
                "response_format": {"type": "json_object"},
            }
        )
        self.assertEqual(status, 200)
        sent = json.loads(self.upstream.requests[-1]["body"].decode("utf-8"))
        self.assertEqual(
            sent["tool_choice"], {"type": "function", "name": "weather"}
        )
        self.assertEqual(sent["reasoning"], {"effort": "high"})
        self.assertEqual(sent["text"], {"format": {"type": "json_object"}})
        self.assertEqual(
            sent["input"][0]["content"],
            [
                {"type": "input_text", "text": "Lihat "},
                {
                    "type": "input_image",
                    "image_url": "https://example.com/a.png",
                    "detail": "high",
                },
            ],
        )

    def test_41_sse_refusal_and_incomplete_events(self):
        self.upstream.fixture["responses_content_type"] = "text/event-stream"
        self.upstream.fixture["responses_events"] = [
            {
                "type": "response.refusal.delta",
                "data": {"type": "response.refusal.delta", "delta": "Maaf"},
            },
            {
                "type": "response.incomplete",
                "data": {
                    "type": "response.incomplete",
                    "response": {
                        "id": "resp_inc",
                        "created_at": 1710000010,
                        "model": "gpt-6.1-sol",
                        "status": "incomplete",
                        "incomplete_details": {"reason": "max_output_tokens"},
                        "usage": {
                            "input_tokens": 5,
                            "output_tokens": 2,
                            "total_tokens": 7,
                        },
                    },
                },
            },
        ]
        status, _, body = self.post_chat(
            {
                "model": "gpt-6.1-sol",
                "messages": [{"role": "user", "content": "Tes"}],
                "stream": True,
            }
        )
        self.assertEqual(status, 200)
        chunks, done = self.parse_sse(body)
        self.assertTrue(done)
        self.assertEqual(chunks[0]["choices"][0]["delta"]["refusal"], "Maaf")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "length")

    def test_42_http_hardening_healthz_413_chunked_and_connection_close(self):
        # /healthz bebas auth
        status, _, body = self.request("GET", "/healthz", gateway_key=None)
        self.assertEqual(status, 200)
        self.assertEqual(self.parse_json(body)["status"], "ok")

        # 401 mengirim Connection: close agar keep-alive tidak korup
        conn = http.client.HTTPConnection("127.0.0.1", self.gateway_port, timeout=3)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=b'{"messages":[{"role":"user","content":"Hi"}]}',
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        resp.read()
        self.assertEqual(resp.status, 401)
        self.assertEqual(resp.getheader("Connection"), "close")
        conn.close()

        # Transfer-Encoding: chunked didukung
        self.upstream.fixture["responses_payload"] = {
            "id": "resp_chunked",
            "output": [],
            "usage": {},
        }
        payload = b'{"model":"gpt-6.1-sol","messages":[{"role":"user","content":"Chunk"}]}'
        chunked_body = (
            f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n0\r\n\r\n"
        )
        conn = http.client.HTTPConnection("127.0.0.1", self.gateway_port, timeout=3)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=chunked_body,
            headers={
                "Authorization": f"Bearer {GATEWAY_KEY}",
                "Content-Type": "application/json",
                "Transfer-Encoding": "chunked",
            },
        )
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.assertEqual(resp.status, 200)

        # 413 jika melebihi max_request_body
        server, thread = self.start_server(max_request_body=32)
        try:
            status, _ = self.request_port(
                server.server_address[1],
                "POST",
                "/v1/chat/completions",
                {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "x" * 100}]},
                authorization=GATEWAY_KEY,
            )
            self.assertEqual(status, 413)
        finally:
            self.stop_admin_server(server, thread)

    def test_63_prompt_cache_key_deterministic_and_explicit_override(self):
        import uuid
        from xingchi_gateway.translate import translate_chat_request

        req_turn_1 = {
            "model": "gpt-6.1-sol",
            "messages": [
                {"role": "system", "content": "System prompt stabil"},
                {"role": "user", "content": "Tolong cek file main.py"},
            ],
        }
        req_turn_2 = {
            "model": "gpt-6.1-sol",
            "messages": [
                {"role": "system", "content": "System prompt stabil"},
                {"role": "user", "content": "Tolong cek file main.py"},
                {"role": "assistant", "content": "Baik"},
                {"role": "user", "content": "Lanjutkan"},
            ],
        }
        t1 = translate_chat_request(req_turn_1)
        t2 = translate_chat_request(req_turn_2)
        uuid.UUID(t1["prompt_cache_key"])
        self.assertEqual(t1["prompt_cache_key"], t2["prompt_cache_key"])

        t_explicit = translate_chat_request(
            {
                "model": "gpt-6.1-sol",
                "messages": [{"role": "user", "content": "Halo"}],
                "prompt_cache_key": "custom-session-42",
            }
        )
        self.assertEqual(t_explicit["prompt_cache_key"], "custom-session-42")

    def test_71_chat_skips_redundant_sanitize_and_strip(self):
        from unittest.mock import patch
        from xingchi_gateway import proxy
        from xingchi_gateway.translate import sanitize_tool_pairs_checked

        items = [
            {"type": "function_call", "call_id": "c1", "name": "ls", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "ok"},
        ]
        cleaned, changed = sanitize_tool_pairs_checked(items)
        self.assertFalse(changed)
        self.assertIs(cleaned, items)

        self.upstream.fixture["responses_payload"] = {
            "id": "resp_once",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
            "usage": {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
        }
        with patch("xingchi_gateway.proxy.sanitize_tool_pairs_checked", side_effect=AssertionError("redundant")),              patch("xingchi_gateway.proxy.strip_instructions", side_effect=AssertionError("redundant")):
            status, _, _ = self.post_chat(
                {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "Hi"}]}
            )
        self.assertEqual(status, 200)

    def test_75_responses_passthrough_auto_derives_prompt_cache_key(self):
        self.upstream.fixture["responses_payload"] = {
            "id": "resp_pc",
            "output": [],
            "usage": {},
        }
        st1, _, _ = self.request(
            "POST",
            "/v1/responses",
            {
                "model": "gpt-6.1-sol",
                "instructions": "Instruksi stabil",
                "input": [{"role": "user", "content": [{"type": "input_text", "text": "Mulai sesi X"}]}],
            },
        )
        self.assertEqual(st1, 200)
        sent1 = json.loads(self.upstream.requests[-1]["body"].decode("utf-8"))

        st2, _, _ = self.request(
            "POST",
            "/v1/responses",
            {
                "model": "gpt-6.1-sol",
                "instructions": "Instruksi stabil",
                "input": [
                    {"role": "user", "content": [{"type": "input_text", "text": "Mulai sesi X"}]},
                    {"role": "assistant", "content": [{"type": "output_text", "text": "Oke"}]},
                    {"role": "user", "content": [{"type": "input_text", "text": "Lanjut"}]},
                ],
            },
        )
        self.assertEqual(st2, 200)
        sent2 = json.loads(self.upstream.requests[-1]["body"].decode("utf-8"))

        import uuid
        self.assertIn("prompt_cache_key", sent1)
        uuid.UUID(sent1["prompt_cache_key"])
        self.assertEqual(sent1["prompt_cache_key"], sent2["prompt_cache_key"])

    def test_77_usage_forwards_cached_and_reasoning_details(self):
        self.upstream.fixture["responses_payload"] = {
            "id": "resp_details",
            "model": "gpt-6.1-sol",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
            "usage": {
                "input_tokens": 500,
                "input_tokens_details": {"cached_tokens": 400},
                "output_tokens": 30,
                "output_tokens_details": {"reasoning_tokens": 12},
                "total_tokens": 530,
            },
        }
        status, _, body = self.post_chat(
            {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "Hi"}]}
        )
        self.assertEqual(status, 200)
        payload = self.parse_json(body)
        self.assertEqual(
            payload["usage"]["prompt_tokens_details"], {"cached_tokens": 400}
        )
        self.assertEqual(
            payload["usage"]["completion_tokens_details"], {"reasoning_tokens": 12}
        )

    def test_80_upstream_receives_deterministic_session_id_header(self):
        import uuid

        self.upstream.fixture["responses_payload"] = {
            "id": "resp_sid",
            "model": "gpt-6.1-sol",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
            "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
        }
        status1, _, _ = self.post_chat(
            {
                "model": "gpt-6.1-sol",
                "messages": [
                    {"role": "system", "content": "Stable system"},
                    {"role": "user", "content": "Session alpha start"},
                ],
            }
        )
        self.assertEqual(status1, 200)
        h1 = {k.lower(): v for k, v in self.upstream.requests[-1]["headers"].items()}

        status2, _, _ = self.post_chat(
            {
                "model": "gpt-6.1-sol",
                "messages": [
                    {"role": "system", "content": "Stable system"},
                    {"role": "user", "content": "Session alpha start"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "Follow-up turn"},
                ],
            }
        )
        self.assertEqual(status2, 200)
        h2 = {k.lower(): v for k, v in self.upstream.requests[-1]["headers"].items()}

        status3, _, _ = self.post_chat(
            {
                "model": "gpt-6.1-sol",
                "messages": [
                    {"role": "system", "content": "Stable system"},
                    {"role": "user", "content": "Different session beta"},
                ],
            }
        )
        self.assertEqual(status3, 200)
        h3 = {k.lower(): v for k, v in self.upstream.requests[-1]["headers"].items()}

        self.assertIn("session_id", h1)
        uuid.UUID(h1["session_id"])
        self.assertEqual(h1["session_id"], h2["session_id"])
        self.assertNotEqual(h1["session_id"], h3["session_id"])

    def test_92_prompt_cache_key_distinguishes_sessions_sharing_long_prefix(self):
        import uuid

        self.upstream.fixture["responses_payload"] = {
            "id": "resp_long",
            "model": "gpt-6.1-sol",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
            "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
        }
        shared_prefix = "<environment>" + ("x" * 2000) + "</environment>\n"

        st1, _, _ = self.post_chat(
            {
                "model": "gpt-6.1-sol",
                "messages": [
                    {"role": "system", "content": "Workspace rules " + ("s" * 1000)},
                    {"role": "user", "content": shared_prefix + "Task A: fix login"},
                ],
            }
        )
        self.assertEqual(st1, 200)
        b1 = json.loads(self.upstream.requests[-1]["body"].decode("utf-8"))
        h1 = {k.lower(): v for k, v in self.upstream.requests[-1]["headers"].items()}

        st2, _, _ = self.post_chat(
            {
                "model": "gpt-6.1-sol",
                "messages": [
                    {"role": "system", "content": "Workspace rules " + ("s" * 1000)},
                    {"role": "user", "content": shared_prefix + "Task A: fix login"},
                    {"role": "assistant", "content": "Sure"},
                    {"role": "user", "content": "Continue"},
                ],
            }
        )
        self.assertEqual(st2, 200)
        b2 = json.loads(self.upstream.requests[-1]["body"].decode("utf-8"))
        h2 = {k.lower(): v for k, v in self.upstream.requests[-1]["headers"].items()}

        st3, _, _ = self.post_chat(
            {
                "model": "gpt-6.1-sol",
                "messages": [
                    {"role": "system", "content": "Workspace rules " + ("s" * 1000)},
                    {"role": "user", "content": shared_prefix + "Task B: add tests"},
                ],
            }
        )
        self.assertEqual(st3, 200)
        b3 = json.loads(self.upstream.requests[-1]["body"].decode("utf-8"))
        h3 = {k.lower(): v for k, v in self.upstream.requests[-1]["headers"].items()}

        uuid.UUID(b1["prompt_cache_key"])
        self.assertEqual(b1["prompt_cache_key"], h1["session_id"])
        self.assertEqual(b1["prompt_cache_key"], b2["prompt_cache_key"])
        self.assertEqual(h1["session_id"], h2["session_id"])
        self.assertNotEqual(b1["prompt_cache_key"], b3["prompt_cache_key"])
        self.assertNotEqual(h1["session_id"], h3["session_id"])

    def test_97_non_string_model_and_cache_key_inputs(self):
        from xingchi_gateway.config import DEFAULT_MODEL
        from xingchi_gateway.translate import (
            derive_prompt_cache_key,
            translate_chat_request,
        )

        with self.assertRaises(ValueError):
            translate_chat_request(
                {"model": 123, "messages": [{"role": "user", "content": "Hi"}]}
            )
        with self.assertRaises(ValueError):
            translate_chat_request(
                {"model": ["gpt"], "messages": [{"role": "user", "content": "Hi"}]}
            )
        self.assertEqual(
            translate_chat_request({"messages": [{"role": "user", "content": "Hi"}]})[
                "model"
            ],
            DEFAULT_MODEL,
        )
        key_int = derive_prompt_cache_key(123, None, [])
        key_str = derive_prompt_cache_key("123", "", [])
        self.assertEqual(key_int, key_str)

    def test_98_non_stream_refusal_and_content_filter(self):
        self.upstream.fixture["responses_payload"] = {
            "id": "resp_refusal",
            "model": "gpt-6.1-sol",
            "status": "incomplete",
            "incomplete_details": {"reason": "content_filter"},
            "output": [
                {
                    "type": "message",
                    "content": [
                        {"type": "refusal", "refusal": "Saya tidak bisa"},
                        {"type": "output_text", "text": "Maaf"},
                    ],
                }
            ],
            "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
        }
        status, _, body = self.post_chat(
            {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "Hi"}]}
        )
        self.assertEqual(status, 200)
        payload = json.loads(body)
        choice = payload["choices"][0]
        self.assertEqual(choice["finish_reason"], "content_filter")
        message = choice["message"]
        self.assertEqual(message["content"], "Maaf")
        self.assertEqual(message["refusal"], "Saya tidak bisa")

    def test_99_strip_instructions_deeply_nested_and_audio_input(self):
        from xingchi_gateway.translate import (
            strip_instructions,
            translate_chat_request,
        )

        deep = {"leaf": 1}
        for _ in range(2500):
            deep = {"nested": deep}
        stripped = strip_instructions({"instructions": "x", "root": deep})
        self.assertNotIn("instructions", stripped)
        node = stripped["root"]
        depth = 0
        while isinstance(node, dict) and "nested" in node:
            node = node["nested"]
            depth += 1
        self.assertEqual(depth, 2500)
        self.assertEqual(node, {"leaf": 1})

        translated = translate_chat_request(
            {
                "model": "gpt-6.1-sol",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Dengar"},
                            {
                                "type": "input_audio",
                                "input_audio": {"data": "AAA", "format": "wav"},
                            },
                        ],
                    }
                ],
            }
        )
        parts = translated["input"][0]["content"]
        self.assertIn(
            {
                "type": "input_audio",
                "input_audio": {"data": "AAA", "format": "wav"},
            },
            parts,
        )

    def test_101_handler_io_bounds_trailers_and_handles_recursion_and_flush(self):
        import io

        from xingchi_gateway.handler_io import HandlerIO, RequestBodyTooLarge

        class DummyHandler(HandlerIO):
            def __init__(self, rfile=None, wfile=None):
                self.rfile = rfile
                self.wfile = wfile

        trailer_heavy = b"0\r\n" + (b"X-T: y\r\n" * 100) + b"\r\n"
        handler = DummyHandler(rfile=io.BytesIO(trailer_heavy))
        with self.assertRaises(RequestBodyTooLarge):
            handler._read_chunked_body(100)

        line_heavy = b"0\r\n" + (b"X: y\r\n" * 100) + b"\r\n"
        handler = DummyHandler(rfile=io.BytesIO(line_heavy))
        with self.assertRaises(RequestBodyTooLarge):
            handler._read_chunked_body(1024 * 1024)

        handler = DummyHandler(rfile=io.BytesIO(b"0\r\n\r\n"))
        self.assertEqual(handler._read_chunked_body(1000), b"")

        deep_json = b"[" * 2000 + b"]" * 2000
        handler = DummyHandler()
        self.assertEqual(handler.parse_json_body(deep_json), (None, False))

        class BrokenWFile:
            def write(self, data):
                return len(data)

            def flush(self):
                raise BrokenPipeError()

        handler = DummyHandler(wfile=BrokenWFile())
        self.assertFalse(handler.flush_client())
        self.assertFalse(handler.write_sse_json({"ok": True}))

        handler = DummyHandler(wfile=io.BytesIO())
        self.assertTrue(handler.flush_client())
        self.assertTrue(handler.write_sse_json({"ok": True}))

    def test_100_derive_prompt_cache_key_distinguishes_image_only_prompts(self):
        from xingchi_gateway.translate import derive_prompt_cache_key

        items_a = [
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": "https://example.com/a.png"}
                ],
            }
        ]
        items_b = [
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": "https://example.com/b.png"}
                ],
            }
        ]
        self.assertNotEqual(
            derive_prompt_cache_key("gpt-6.1-sol", "", items_a),
            derive_prompt_cache_key("gpt-6.1-sol", "", items_b),
        )
