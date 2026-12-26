"""Tes ketahanan streaming: readiness chunk, text recovery, keepalive, dan EOF jujur."""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from xingchi_gateway.translate import ChatStreamState

from .helpers import GATEWAY_KEY, GatewayTestCase


class _ResilienceUpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length:
            self.rfile.read(length)
        mode = self.server.mode
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()

        if mode == "slow_keepalive":
            self.wfile.write(
                b'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_ka","created_at":1,"model":"gpt-6.1-sol"}}\n\n'
            )
            self.wfile.flush()
            time.sleep(0.25)
            self.wfile.write(
                b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"Halo"}\n\n'
            )
            self.wfile.write(
                b'event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp_ka","status":"completed","usage":{"input_tokens":5,"output_tokens":1,"total_tokens":6}}}\n\n'
            )
            self.wfile.flush()
        elif mode == "raw_eof":
            self.wfile.write(
                b'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_eof","created_at":1,"model":"gpt-6.1-sol"}}\n\n'
            )
            self.wfile.write(
                b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"Potong"}\n\n'
            )
            self.wfile.flush()
        elif mode == "done_empty":
            self.wfile.write(
                b'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_empty","created_at":1,"model":"gpt-6.1-sol"}}\n\n'
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        elif mode == "hang_timeout":
            self.wfile.write(
                b'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_to","created_at":1,"model":"gpt-6.1-sol"}}\n\n'
            )
            self.wfile.flush()
            time.sleep(0.45)
        elif mode == "failed_with_msg":
            self.wfile.write(
                b'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_fail","created_at":1,"model":"gpt-6.1-sol"}}\n\n'
            )
            self.wfile.write(
                b'event: response.failed\ndata: {"type":"response.failed","response":{"id":"resp_fail","status":"failed","error":{"code":"server_error","message":"Upstream engine overloaded"}}}\n\n'
            )
            self.wfile.flush()


class _Flaky502Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    attempts = 0

    def log_message(self, format, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length:
            self.rfile.read(length)
        type(self).attempts += 1
        self.close_connection = True
        if type(self).attempts == 1:
            body = b'{"error":{"message":"Bad gateway transient","code":"bad_gateway"}}'
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            return
        body = (
            b'{"id":"resp_ok_retry","model":"gpt-6.1-sol","status":"completed",'
            b'"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Pulih"}]}],'
            b'"usage":{"input_tokens":4,"output_tokens":2,"total_tokens":6}}'
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)


class StreamResilienceTests(GatewayTestCase):
    def test_59_readiness_chunk_and_text_recovery_without_duplication(self):
        state = ChatStreamState("gpt-6.1-sol")

        # response.created langsung emit initial role chunk agar OmniRoute tidak timeout
        c1 = state.translate_event(
            "response.created",
            {
                "type": "response.created",
                "response": {"id": "resp_r1", "created_at": 1710000200, "model": "gpt-6.1-sol"},
            },
        )
        self.assertEqual(len(c1), 1)
        self.assertEqual(c1[0]["choices"][0]["delta"], {"role": "assistant", "content": ""})

        # Event reasoning berikutnya tidak boleh mengulang role
        c2 = state.translate_event(
            "response.reasoning_summary_text.delta",
            {"type": "response.reasoning_summary_text.delta", "delta": "thinking..."},
        )
        self.assertEqual(c2, [])

        # Sebagian delta masuk tanpa output_index, lalu .done melengkapi sisanya tanpa duplikasi
        c3 = state.translate_event(
            "response.output_text.delta",
            {"type": "response.output_text.delta", "delta": "Halo "},
        )
        self.assertEqual(c3[0]["choices"][0]["delta"], {"content": "Halo "})

        c4 = state.translate_event(
            "response.output_text.done",
            {
                "type": "response.output_text.done",
                "output_index": 0,
                "content_index": 0,
                "text": "Halo dunia",
            },
        )
        self.assertEqual(len(c4), 1)
        self.assertEqual(c4[0]["choices"][0]["delta"], {"content": "dunia"})

        # output_item.done dan response.completed tidak boleh mengulang teks yang sudah dikirim
        c5 = state.translate_event(
            "response.output_item.done",
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "Halo dunia"}],
                },
            },
        )
        self.assertEqual(c5, [])

        # Item message kedua yang sama sekali tidak punya .delta harus direcover di completed
        c6 = state.translate_event(
            "response.completed",
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_r1",
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": "Halo dunia"}],
                        },
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": " Tambahan."}],
                        },
                    ],
                },
            },
        )
        self.assertEqual(c6[0]["choices"][0]["delta"], {"content": " Tambahan."})
        self.assertEqual(c6[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(state.text_chars, len("Halo dunia Tambahan."))

    def _run_with_custom_upstream(self, mode: str, **server_kwargs):
        up = ThreadingHTTPServer(("127.0.0.1", 0), _ResilienceUpstreamHandler)
        up.daemon_threads = True
        up.mode = mode
        up_thread = threading.Thread(target=up.serve_forever, daemon=True)
        up_thread.start()
        gw, gw_thread = self.start_server(
            base_url=f"http://127.0.0.1:{up.server_address[1]}",
            **server_kwargs,
        )
        try:
            status, body = self.request_port(
                gw.server_address[1],
                "POST",
                "/v1/chat/completions",
                {
                    "model": "gpt-6.1-sol",
                    "messages": [{"role": "user", "content": "Tes"}],
                    "stream": True,
                },
                authorization=GATEWAY_KEY,
            )
            return status, body
        finally:
            self.stop_admin_server(gw, gw_thread)
            up.shutdown()
            up.server_close()
            up_thread.join(timeout=2)

    def test_92_keepalive_stops_when_flush_fails_and_write_done_returns_flush(self):
        from xingchi_gateway.handler_io import HandlerIO
        from xingchi_gateway.stream_proxy import _SseKeepalive

        class FakeHandler(HandlerIO):
            def __init__(self, flush_result):
                self.writes = 0
                self.flushes = 0
                self.flush_result = flush_result

            def write_bytes(self, payload):
                self.writes += 1
                return True

            def flush_client(self):
                self.flushes += 1
                return self.flush_result

        handler = FakeHandler(False)
        keepalive = _SseKeepalive(handler, 0.01)
        self.assertFalse(keepalive.write_bytes(b"x"))
        self.assertTrue(keepalive._dead)
        self.assertEqual(handler.flushes, 1)

        handler2 = FakeHandler(False)
        keepalive2 = _SseKeepalive(handler2, 0.01)
        keepalive2._loop()
        self.assertTrue(keepalive2._dead)
        self.assertEqual(handler2.flushes, 1)
        self.assertIsNone(keepalive._loop())

        handler3 = FakeHandler(False)
        self.assertFalse(handler3.write_done())
        self.assertEqual(handler3.writes, 1)
        self.assertEqual(handler3.flushes, 1)

        handler4 = FakeHandler(True)
        self.assertTrue(handler4.write_done())
        self.assertEqual(handler4.writes, 1)
        self.assertEqual(handler4.flushes, 1)

    def test_93_passthrough_preserves_event_names_reframes_multiline_and_escaped_instructions(self):
        from unittest.mock import patch
        from xingchi_gateway import stream_proxy

        class FakeResponse:
            status = 200
            headers = {"Content-Type": "text/event-stream"}

            def close(self):
                pass

        class FakeHandler(stream_proxy.StreamMixin):
            def __init__(self):
                self.output = b""

            def start_sse(self, *args, **kwargs):
                pass

            def write_bytes(self, payload):
                self.output += payload
                return True

            def flush_client(self):
                return True

            def request_path(self):
                return "/v1/responses"

            def _log_event(self, message):
                pass

            def dump_response(self, trace, stream=False):
                pass

            def _keepalive_interval(self):
                return 0.0

            def accumulate_sse(self, trace, data):
                pass

            def capture_stream_usage(self, trace, event):
                pass

            def capture_error(self, trace, message, code=None):
                pass

        # Raw wire JSON uses a literal unicode escape for the instructions key,
        # and a JSON string value containing a newline to exercise multiline data.
        events = [
            (
                "custom.event",
                '{"type":"custom.event","nested":{"\\u0069nstructions":"LEAKED_PROMPT"},"json":"a\\nb"}',
            ),
            (
                "response.completed",
                '{"type":"response.completed","response":{"id":"r","status":"completed"}}',
            ),
        ]
        handler = FakeHandler()
        with patch.object(stream_proxy, "read_stream_response", return_value=iter(events)):
            handler.stream_passthrough_responses(FakeResponse())
        text = handler.output.decode("utf-8")
        self.assertIn("event: custom.event\n", text)
        self.assertNotIn("LEAKED_PROMPT", text)
        self.assertIn('data: {"type":"custom.event"', text)
        self.assertIn('data: {"type":"response.completed"', text)

        # Multiline data is split into separate data: lines and rejoined by clients.
        handler2 = FakeHandler()
        with patch.object(
            stream_proxy,
            "read_stream_response",
            return_value=iter([("multi", '{"a":1}\n{"b":2}')]),
        ):
            handler2.stream_passthrough_responses(FakeResponse())
        self.assertIn(
            'event: multi\ndata: {"a":1}\ndata: {"b":2}\n\n',
            handler2.output.decode("utf-8"),
        )

    def test_94_passthrough_records_trace_error_on_upstream_eof_stream_error_and_response_failed(self):
        from unittest.mock import patch
        from xingchi_gateway import stream_proxy
        from xingchi_gateway.trace import RequestTrace

        class FakeResponse:
            status = 200
            headers = {"Content-Type": "text/event-stream"}

            def __init__(self, items):
                self.items = items

            def readline(self, *args):
                return b""

            def close(self):
                pass

        class FakeHandler(stream_proxy.StreamMixin):
            def start_sse(self, *args, **kwargs):
                pass

            def write_bytes(self, payload):
                return True

            def flush_client(self):
                return True

            def request_path(self):
                return "/v1/responses"

            def _log_event(self, message):
                pass

            def dump_response(self, trace, stream=False):
                pass

            def _keepalive_interval(self):
                return 0.0

            def capture_error(self, trace, message, code=None):
                if trace is not None:
                    trace.error = f"{code}: {message}"

            def accumulate_sse(self, trace, data):
                pass

            def capture_stream_usage(self, trace, event):
                pass

        handler = FakeHandler()
        trace = RequestTrace(config=self.config, context={"route": "/v1/responses"})
        with patch.object(stream_proxy, "read_stream_response", return_value=iter([])):
            handler.stream_passthrough_responses(FakeResponse([]), trace)
        self.assertIn("upstream_eof", trace.error or "")

        trace2 = RequestTrace(config=self.config, context={"route": "/v1/responses"})
        with patch.object(
            stream_proxy,
            "read_stream_response",
            side_effect=stream_proxy.UpstreamStreamError("upstream_read_error", "boom"),
        ):
            handler.stream_passthrough_responses(FakeResponse([]), trace2)
        self.assertIn("upstream_read_error", trace2.error or "")

        trace3 = RequestTrace(config=self.config, context={"route": "/v1/responses"})
        events = [
            (
                "response.failed",
                '{"type":"response.failed","response":{"error":{"message":"bad","code":"server_error"}}}',
            )
        ]
        with patch.object(stream_proxy, "read_stream_response", return_value=iter(events)):
            handler.stream_passthrough_responses(FakeResponse(events), trace3)
        self.assertIn("bad", trace3.error or "")

        trace4 = RequestTrace(self.config, context={"route": "/v1/responses"})
        standalone_error = [
            (
                "error",
                '{"type":"error","error":{"message":"standalone upstream failure","code":"server_error"}}',
            )
        ]
        with patch.object(
            stream_proxy, "read_stream_response", return_value=iter(standalone_error)
        ):
            handler.stream_passthrough_responses(FakeResponse(standalone_error), trace4)
        self.assertIn("standalone upstream failure", trace4.error or "")
        self.assertNotIn("upstream_eof", trace4.error or "")

    def test_95_chat_stream_standalone_error_whitespace_buffering_and_redaction(self):
        import io
        from unittest.mock import patch
        from xingchi_gateway import stream_proxy
        from xingchi_gateway.translate import ChatStreamState

        # Standalone error event handled cleanly
        state = ChatStreamState("gpt-6.1-sol")
        chunks = state.translate_event(
            "error",
            {"type": "error", "error": {"message": "Upstream failed", "code": "server_error"}},
        )
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "error")
        self.assertEqual(chunks[-1]["error"]["message"], "Upstream failed")

        # Leading whitespace buffered across retry, not leaked; flushed on completion
        state2 = ChatStreamState("gpt-6.1-sol")
        self.assertEqual(
            state2.translate_event(
                "response.output_text.delta",
                {"type": "response.output_text.delta", "delta": "  "},
            ),
            [],
        )
        state2.reset_for_retry()
        self.assertEqual(state2.take_pending_ws(), "")
        state2.translate_event(
            "response.output_text.delta",
            {"type": "response.output_text.delta", "delta": " \n"},
        )
        done = state2.translate_event(
            "response.completed",
            {"type": "response.completed", "response": {"id": "r", "status": "completed"}},
        )
        contents = [c["choices"][0]["delta"].get("content") for c in done if c["choices"][0]["delta"].get("content")]
        self.assertIn(" \n", contents)

        # Pending whitespace is bounded and emitted; visible output flag set
        state3 = ChatStreamState("gpt-6.1-sol")
        state3.translate_event(
            "response.output_text.delta",
            {"type": "response.output_text.delta", "delta": " \n" * 100},
        )
        self.assertEqual(state3._pending_ws_len, 200)
        self.assertFalse(state3.has_visible_output())
        emitted = state3.translate_event(
            "response.output_text.delta",
            {"type": "response.output_text.delta", "delta": " " * 100},
        )
        self.assertTrue(emitted)
        self.assertTrue(state3.has_visible_output())
        self.assertEqual(state3._pending_ws_len, 0)

        # Secret redaction in STREAM_RETRY and STREAM_FINISH logs
        buf = io.StringIO()
        secret = "sk-secretvalue123456"
        events = [
            (
                "response.failed",
                f'{{"type":"response.failed","response":{{"error":{{"message":"bad {secret} Bearer tok123","code":"server_error"}}}}}}',
            )
        ]
        retries = [0]

        def reopen():
            retries[0] += 1
            return None, 200, "application/json", None

        class FakeResponse:
            status = 200
            headers = {"Content-Type": "text/event-stream"}

            def __init__(self, items):
                self.items = items

            def close(self):
                pass

        class FakeHandler(stream_proxy.StreamMixin):
            def start_sse(self, *args, **kwargs):
                pass

            def write_bytes(self, payload):
                return True

            def flush_client(self):
                return True

            def request_path(self):
                return "/v1/chat/completions"

            def _log_event(self, message):
                buf.write(message + "\n")

            def dump_response(self, trace, stream=False):
                pass

            def _keepalive_interval(self):
                return 0.0

            def capture_error(self, trace, message, code=None):
                pass

            def accumulate_sse(self, trace, data):
                pass

            def capture_stream_usage(self, trace, event):
                pass

        handler = FakeHandler()
        with patch.object(stream_proxy, "read_stream_response", return_value=iter(events)):
            handler.stream_chat_response(
                FakeResponse(events),
                {"model": "gpt-6.1-sol"},
                reopen_upstream=reopen,
                retry_delay=0,
            )
        logs = buf.getvalue()
        self.assertIn("STREAM_RETRY", logs)
        self.assertIn("STREAM_FINISH", logs)
        self.assertNotIn(secret, logs)
        self.assertNotIn("Bearer tok123", logs)

    def test_60_sse_keepalive_sent_during_upstream_silence(self):
        status, body = self._run_with_custom_upstream(
            "slow_keepalive", sse_keepalive_seconds=0.05
        )
        self.assertEqual(status, 200)
        text = body.decode("utf-8")
        self.assertIn(": keepalive\n\n", text)
        chunks, done = self.parse_sse(body)
        self.assertTrue(done)
        combined = "".join(
            c["choices"][0]["delta"].get("content", "") for c in chunks
        )
        self.assertEqual(combined, "Halo")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

    def test_61_upstream_eof_timeout_and_empty_done_never_forge_stop(self):
        for mode, kwargs in (
            ("raw_eof", {}),
            ("done_empty", {}),
            ("hang_timeout", {"upstream_timeout": 0.15, "sse_keepalive_seconds": 0.0}),
        ):
            with self.subTest(mode=mode):
                status, body = self._run_with_custom_upstream(mode, **kwargs)
                self.assertEqual(status, 200)
                chunks, done = self.parse_sse(body)
                self.assertFalse(done)
                finishes = [c["choices"][0]["finish_reason"] for c in chunks]
                self.assertNotIn("stop", finishes)

    def test_64_fast_retry_on_instant_502_and_response_failed_error_message(self):
        status, body = self._run_with_custom_upstream("failed_with_msg")
        self.assertEqual(status, 200)
        chunks, done = self.parse_sse(body)
        self.assertTrue(done)
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "error")
        self.assertEqual(
            chunks[-1]["error"],
            {
                "message": "Upstream engine overloaded",
                "type": "upstream_error",
                "code": "server_error",
            },
        )

        _Flaky502Handler.attempts = 0
        up = ThreadingHTTPServer(("127.0.0.1", 0), _Flaky502Handler)
        up.daemon_threads = True
        up_thread = threading.Thread(target=up.serve_forever, daemon=True)
        up_thread.start()
        gw, gw_thread = self.start_server(
            base_url=f"http://127.0.0.1:{up.server_address[1]}"
        )
        try:
            st, resp_body = self.request_port(
                gw.server_address[1],
                "POST",
                "/v1/chat/completions",
                {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "Tes"}]},
                authorization=GATEWAY_KEY,
            )
            self.assertEqual(st, 200)
            self.assertEqual(_Flaky502Handler.attempts, 2)
            payload = self.parse_json(resp_body)
            self.assertEqual(payload["choices"][0]["message"]["content"], "Pulih")
        finally:
            self.stop_admin_server(gw, gw_thread)
            up.shutdown()
            up.server_close()
            up_thread.join(timeout=2)

    def test_67_stream_passthrough_fast_path_and_usage(self):
        import json
        from unittest.mock import patch
        from xingchi_gateway import stream_proxy

        self.upstream.fixture["responses_content_type"] = "text/event-stream"
        self.upstream.fixture["responses_events"] = [
            {
                "type": "response.created",
                "data": {
                    "type": "response.created",
                    "response": {"id": "resp_p1", "instructions": "SECRET_PROMPT"},
                },
            },
            {
                "type": "response.output_text.delta",
                "data": {"type": "response.output_text.delta", "delta": "Halo"},
            },
            {
                "type": "response.completed",
                "data": {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_p1",
                        "status": "completed",
                        "usage": {"input_tokens": 11, "output_tokens": 4, "total_tokens": 15},
                    },
                },
            },
        ]
        orig_strip = stream_proxy.strip_instructions
        strip_calls = []

        def spy_strip(val):
            strip_calls.append(val)
            return orig_strip(val)

        with patch("xingchi_gateway.stream_proxy.strip_instructions", side_effect=spy_strip):
            status, _, body = self.request(
                "POST",
                "/v1/responses",
                {"model": "gpt-6.1-sol", "input": "Hi", "stream": True},
            )
        self.assertEqual(status, 200)
        text = body.decode("utf-8")
        self.assertNotIn("SECRET_PROMPT", text)
        self.assertIn("Halo", text)
        # Hanya event yang memang memuat "instructions" yang di-strip
        self.assertEqual(len(strip_calls), 1)

    def test_68_stream_chat_state_many_deltas_and_reconcile(self):
        import json, time

        state = ChatStreamState("gpt-6.1-sol")
        state.translate_event(
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"id": "fc_1", "call_id": "c1", "type": "function_call", "name": "w", "arguments": ""},
            },
        )
        t0 = time.monotonic()
        prefix = '{"data":"'
        state.translate_event(
            "response.function_call_arguments.delta",
            {"type": "response.function_call_arguments.delta", "output_index": 0, "delta": prefix},
        )
        for _ in range(10000):
            state.translate_event(
                "response.function_call_arguments.delta",
                {"type": "response.function_call_arguments.delta", "output_index": 0, "delta": "ab"},
            )
        full_args = prefix + ("ab" * 10000) + '"}'
        tail = state.translate_event(
            "response.function_call_arguments.done",
            {"type": "response.function_call_arguments.done", "output_index": 0, "arguments": full_args},
        )
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 1.0)
        self.assertEqual(len(tail), 1)
        self.assertEqual(tail[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"], '"}')

    def test_73_in_stream_retry_on_pre_content_response_failed(self):
        from unittest.mock import patch

        class _InStreamRetryHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            attempts = 0
            scenario = "recover_after_ws"

            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                type(self).attempts += 1
                n = type(self).attempts
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()

                if type(self).scenario == "recover_after_ws":
                    if n == 1:
                        self.wfile.write(
                            b'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_a1","created_at":1,"model":"gpt-6.1-sol"}}\n\n'
                        )
                        self.wfile.write(
                            b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"\\n"}\n\n'
                        )
                        self.wfile.write(
                            'event: response.failed\ndata: {"type":"response.failed","response":{"id":"resp_a1","status":"failed","error":{"code":"upstream_error","message":"站点出错了，请稍后重试"}}}\n\n'.encode(
                                "utf-8"
                            )
                        )
                    else:
                        self.wfile.write(
                            b'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_a2","created_at":2,"model":"gpt-6.1-sol"}}\n\n'
                        )
                        self.wfile.write(
                            b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"Pulih otomatis"}\n\n'
                        )
                        self.wfile.write(
                            b'event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp_a2","status":"completed","usage":{"input_tokens":10,"output_tokens":3,"total_tokens":13}}}\n\n'
                        )
                elif type(self).scenario == "after_visible_text":
                    self.wfile.write(
                        b'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_v1","created_at":1,"model":"gpt-6.1-sol"}}\n\n'
                    )
                    self.wfile.write(
                        b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"Sudah mulai"}\n\n'
                    )
                    self.wfile.write(
                        b'event: response.failed\ndata: {"type":"response.failed","response":{"id":"resp_v1","status":"failed","error":{"code":"upstream_error","message":"Mid-stream crash"}}}\n\n'
                    )
                elif type(self).scenario == "always_fail":
                    self.wfile.write(
                        b'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_f","created_at":1,"model":"gpt-6.1-sol"}}\n\n'
                    )
                    self.wfile.write(
                        b'event: response.failed\ndata: {"type":"response.failed","response":{"id":"resp_f","status":"failed","error":{"code":"upstream_error","message":"Still failing"}}}\n\n'
                    )
                self.wfile.flush()

        up = ThreadingHTTPServer(("127.0.0.1", 0), _InStreamRetryHandler)
        up.daemon_threads = True
        up_thread = threading.Thread(target=up.serve_forever, daemon=True)
        up_thread.start()
        gw, gw_thread = self.start_server(
            base_url=f"http://127.0.0.1:{up.server_address[1]}",
            sse_keepalive_seconds=0.0,
        )
        try:
            with patch("xingchi_gateway.stream_proxy.time.sleep", return_value=None):
                # 1) Gagal setelah whitespace -> retry 1x -> sukses tanpa duplikasi role
                _InStreamRetryHandler.attempts = 0
                _InStreamRetryHandler.scenario = "recover_after_ws"
                st, body = self.request_port(
                    gw.server_address[1],
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "gpt-6.1-sol",
                        "messages": [{"role": "user", "content": "Tes"}],
                        "stream": True,
                    },
                    authorization=GATEWAY_KEY,
                )
                self.assertEqual(st, 200)
                self.assertEqual(_InStreamRetryHandler.attempts, 2)
                chunks, done = self.parse_sse(body)
                self.assertTrue(done)
                self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
                role_chunks = [c for c in chunks if "role" in c["choices"][0]["delta"]]
                self.assertEqual(len(role_chunks), 1)
                text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
                self.assertIn("Pulih otomatis", text)

                # 2) Sudah ada teks nyata -> tidak retry, error langsung diteruskan
                _InStreamRetryHandler.attempts = 0
                _InStreamRetryHandler.scenario = "after_visible_text"
                st, body = self.request_port(
                    gw.server_address[1],
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "gpt-6.1-sol",
                        "messages": [{"role": "user", "content": "Tes"}],
                        "stream": True,
                    },
                    authorization=GATEWAY_KEY,
                )
                self.assertEqual(st, 200)
                self.assertEqual(_InStreamRetryHandler.attempts, 1)
                chunks, done = self.parse_sse(body)
                self.assertTrue(done)
                self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "error")
                self.assertEqual(chunks[-1]["error"]["message"], "Mid-stream crash")

                # 3) Gagal terus -> berhenti maksimal 2 attempt (1x retry)
                _InStreamRetryHandler.attempts = 0
                _InStreamRetryHandler.scenario = "always_fail"
                st, body = self.request_port(
                    gw.server_address[1],
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "gpt-6.1-sol",
                        "messages": [{"role": "user", "content": "Tes"}],
                        "stream": True,
                    },
                    authorization=GATEWAY_KEY,
                )
                self.assertEqual(st, 200)
                self.assertEqual(_InStreamRetryHandler.attempts, 2)
                chunks, done = self.parse_sse(body)
                self.assertTrue(done)
                self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "error")
                self.assertEqual(chunks[-1]["error"]["message"], "Still failing")
        finally:
            self.stop_admin_server(gw, gw_thread)
            up.shutdown()
            up.server_close()
            up_thread.join(timeout=2)
