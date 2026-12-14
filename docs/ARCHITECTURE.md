# xingchi-gateway Architecture

A zero-dependency Python stdlib local gateway that translates OpenAI Chat Completions clients to upstream Xingchi `POST /v1/responses`, alongside `/v1/responses` passthrough.

## Module Map

| Module | Responsibility | Boundary |
| --- | --- | --- |
| `gateway.py` | Thin entrypoint: imports `run` and starts the server. | No protocol or configuration logic. |
| `xingchi_gateway/config.py` | `GatewayConfig` dataclass, `.env` loader, defaults, and validation for port/timeout, SSE keepalive, input compaction, transcript budget (`compact_max_chars`), tool pruning (`prune_*`), `prompt_cache_key`, max request body, key cooldown, and `keys_file`/`admin_token`/`debug_*`/`stats_file`. | No network calls; does not start the server. |
| `xingchi_gateway/translate.py` | Pure translation functions for Chat -> Responses and Responses -> Chat: object `tool_choice`, `input_image`, `reasoning_effort`, `response_format`, `sanitize_tool_pairs_checked`/`sanitize_tool_pairs`, `derive_prompt_cache_key`, usage (including `cached_tokens`), `finish_reason`, tools, and `stream_translate` re-exports. | No I/O, no env reads, no sockets. |
| `xingchi_gateway/stream_translate.py` | `ChatStreamState` and terminal chunk builders (`stream_closed_chunk`/`stream_done_chunk`), including initial readiness chunk, `.done`/completed text and refusal reconciliation, `response.failed` error extraction, `has_visible_output()`, and `reset_for_retry()`. | No I/O, no env reads, no sockets. |
| `xingchi_gateway/stream_tools.py` | `_StreamToolsMixin` and `json_string`: streaming tool-call registration, `output_index`/item lookup, argument delta emission, and `.done` argument reconciliation inherited by `ChatStreamState`. | No I/O, no env reads, no sockets. |
| `xingchi_gateway/compaction.py` | Pure incremental Smart Folding (`fold`/`drop`/`off`) for agent requests (`tools`/`function_call`), transcript character budget (`compact_max_chars`), tool-pair preservation, and `session_turn_limit_exceeded` detection; re-exports `prune_old_tool_outputs`. | No I/O, no env reads, no sockets. |
| `xingchi_gateway/pruning.py` | Cache-safe observation masking (`prune_old_tool_outputs`): trigger-gated, front-aligned bucket pruning of oversized old `function_call_output` payloads plus shared text/JSON compaction helpers. | No I/O, no env reads, no sockets. |
| `xingchi_gateway/upstream.py` | Single upstream network module: thread-safe stdlib HTTP/HTTPS keep-alive pool (`TCP_NODELAY`, releases connections only when fully drained, falls back to `urllib` when a proxy is set), `Authorization`/User-Agent headers, SSE line reader raising typed `UpstreamStreamError`, and error conversion into `UpstreamFailure`. | Does not write responses to clients. |
| `xingchi_gateway/keystore.py` | Atomic `0600` JSON key store, hot reload, thread-safe lock, single-pass `resolve_group_for_request`, per-group round-robin key rotation, failover cooldown tracking, and masked display views. | No network calls. |
| `xingchi_gateway/admin.py` | Group/key management API, key cooldown reset, and `GET /admin/api/stats` gated by admin Bearer auth, with upstream key validation, protocol detection, and masked responses; loads `admin.html` once at import time. | Never writes secrets to logs. |
| `xingchi_gateway/admin.html` | Single-page admin UI asset (inline HTML/CSS/JS) loaded by `admin.py` from disk, including Usage tables (today, 7-day by group/model, cache %, refresh) and key cooldown reset controls; must be deployed with the package. | No external assets or frameworks; talks only to `/admin/api/*`. |
| `xingchi_gateway/handler_io.py` | `HandlerIO` mixin: writes body/JSON/SSE to clients, sends standard error responses (`Connection: close`), reads inbound bodies (including `Transfer-Encoding: chunked` and `413` size limits), plus `close_quietly` and `sanitize_json_body`. | No routing, no upstream calls, no auth checks. |
| `xingchi_gateway/proxy.py` | `ProxyMixin` (combines `TraceMixin` + `StreamMixin`): proxies models/responses/chat, runs proactive compaction + pruning + 1x reactive `400` retry, 1x fast retry on instant `502`/`503`/`504` drops, multi-key group failover, and upstream failure mapping. | No top-level routing or gateway auth checks. |
| `xingchi_gateway/trace.py` | `RequestTrace` and `TraceMixin`: route context, per-phase debug dump hooks, and per-request usage stats recording. | Does not touch client sockets or upstream network. |
| `xingchi_gateway/stream_proxy.py` | `StreamMixin`: streams Responses SSE passthrough and translates Responses SSE into Chat Completions chunks, with periodic `: keepalive` comments, honest EOF/error termination, and 1x transparent in-stream retry on pre-content `response.failed`. | No top-level routing or gateway auth checks. |
| `xingchi_gateway/debugdump.py` | Per-request `0600` JSON dumps (`inbound`/`upstream`/`response`) when `GATEWAY_DEBUG_DUMP` is enabled, with body clamping and SSE accumulation. | No network calls, never logs secrets, errors go to stderr only. |
| `xingchi_gateway/stats.py` | Appends one JSONL record per completed model request (5 MB rotation, streams `.1` + active file, cached signature + `heapq.nlargest`) and aggregates `today`/`last_7_days`/`recent` (including `compacted` and `cached_tokens`) for `/admin`. | No network calls, never logs secrets, errors go to stderr only. |
| `xingchi_gateway/server.py` | `ThreadingHTTPServer`, `GatewayHandler` (`HandlerIO` + `ProxyMixin` + `BaseHTTPRequestHandler`), gateway auth (exempting `/healthz`), routing, request logging, and helper re-exports. | Delegates I/O to `handler_io`, network to `upstream`, group keys to `keystore`, and admin UI/API to `admin`. |
| `tests/` | `helpers.py` (fake upstream + base test case) and focused test suites: `test_translate_proxy.py`, `test_tool_calling.py`, `test_stream_resilience.py`, `test_upstream_pool.py`, `test_keystore.py`, `test_group_routing.py`, `test_admin.py`, `test_debugdump.py`, `test_stats.py`, `test_compaction.py`. | Repository only; not required at runtime. |

## Request Flow

1. A client sends a request to the gateway at `127.0.0.1:8789`.
2. `server.GatewayHandler` validates gateway authentication and dispatches to the target endpoint.
3. For `/v1/chat/completions`, `translate.translate_chat_request` converts the request body to Responses format (including a deterministic `prompt_cache_key`); `proxy.ProxyMixin` applies compaction/pruning if needed and sends the request via `upstream.request_upstream`.
4. Upstream responses are translated back by `translate` (non-streaming) or mapped per SSE event by `ChatStreamState` in `stream_proxy` (streaming, with keepalive and 1x pre-content retry on transient `response.failed`).
5. Upstream `instructions` fields are always stripped (`strip_instructions`) so injected account system prompts never leak to clients.
