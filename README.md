# xingchi-gateway

[![CI](https://github.com/Lyravein/xingchi-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/Lyravein/xingchi-gateway/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![Zero Dependencies](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen)

A zero-dependency Python stdlib local gateway for `api.xingchiapi.com`. Because upstream disables `/v1/chat/completions` and rejects non-coding clients, `xingchi-gateway` forwards requests to `POST /v1/responses` with a coding-client `User-Agent` and translates responses (including streaming SSE and tool calls) back to the OpenAI Chat Completions format, alongside `/v1/responses` passthrough.

## Architecture

```mermaid
flowchart LR
  Client["OpenAI / Coding Client"] --> Server["server.py (Auth & Routing)"]
  Server --> Limit["ratelimit.py (RPM, Concurrency & 429 Circuit)"]
  Limit --> Translate["translate.py (Chat <-> Responses)"]
  Translate --> Compact["compaction.py & pruning.py (Smart Folding + Auto-Prune)"]
  Compact --> Proxy["proxy.py & stream_proxy.py (Failover, Keepalive, Retry)"]
  Proxy --> Pool["upstream.py (HTTP/HTTPS Keep-Alive Pool)"]
  Pool --> Upstream["api.xingchiapi.com /v1/responses"]
  Server -.-> Admin["admin.py + admin.html (Keys & Usage UI)"]
  Proxy -.-> Obs["trace.py + stats.py (JSONL Stats & Debug Dumps)"]
```

## Features

- **Zero dependencies**: Runs on Python 3 standard library only (`python3 gateway.py`).
- **Chat Completions <-> Responses translation**: Supports streaming SSE, `tools`, `tool_choice` (string or object), `image_url`, `reasoning_effort`, `response_format`, and `usage` mapping.
- **100-message session limit bypass (Smart Folding)**: Proactively folds older agent history into a structured transcript message (`GATEWAY_MAX_INPUT_ITEMS=90`), caps transcript size (`GATEWAY_COMPACT_MAX_CHARS=60000`), and retries 1x reactively if upstream returns `session_turn_limit_exceeded`.
- **Tool-calling hardening**: Sanitizes orphan `function_call_output` / dangling `function_call` pairs, recovers streaming tool arguments from `.done` events, and preserves `finish_reason: "tool_calls"` on early stream termination.
- **Multi-key groups, failover & rate limiting**: Round-robin key pools per route slug (`/slug/v1/...`) with automatic failover and cooldown on `429`/`401` (`403` passed through as-is), upstream `429` circuit breaker (works for both single `env` keys and multi-key groups, with `Retry-After` and automatic escalation on account suspension), plus optional inbound RPM/burst and concurrency caps.
- **Upstream connection pooling**: Thread-safe stdlib HTTP/HTTPS keep-alive pool with automatic stale-socket retry (falls back to `urllib` when an HTTP/HTTPS proxy is configured).
- **Streaming resilience**: Emits an initial readiness chunk on `response.created`/`in_progress`, sends periodic `: keepalive` SSE comments during long reasoning pauses, recovers text/tool arguments from `.done` and `response.completed`, retries once on instant `502`/`503`/`504` drops and pre-content `response.failed` errors, and avoids faking `finish_reason: "stop"` on truncated streams.
- **Observability**: Per-request JSONL usage stats (`stats.jsonl` with 5 MB rotation and `cached_tokens` tracking), `/admin` Usage dashboard, stderr diagnostic logs (`COMPACT`, `PRUNE`, `RETRY`, `FAILOVER`, `STREAM_RETRY`, `STREAM_FINISH`, `STREAM_INCOMPLETE`), and opt-in `0600` debug body dumps.

## Quick Start

```bash
cp .env.example .env
# Set XINGCHI_API_KEY in .env (optional if using multi-key mode with GATEWAY_ADMIN_TOKEN or keys.json)
python3 gateway.py
```

Or install it locally as a CLI entrypoint (`pyproject.toml`, zero external dependencies):

```bash
pip install -e .
xingchi-gateway
```

Verify the server is running (`127.0.0.1:8789`, default model `gpt-6.1-sol`):

```bash
curl -s http://127.0.0.1:8789/healthz
```

Non-streaming chat request:

```bash
curl -s http://127.0.0.1:8789/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gpt-6.1-sol","messages":[{"role":"user","content":"Hello"}]}'
```

Streaming chat request:

```bash
curl -N http://127.0.0.1:8789/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gpt-6.1-sol","stream":true,"messages":[{"role":"user","content":"Hello"}]}'
```

If `GATEWAY_API_KEY` is configured, pass `Authorization: Bearer <key>` on `/v1/...` and `/<slug>/v1/...` requests.

## Endpoints

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `GET`, `HEAD` | `/`, `/healthz` | None | Healthcheck returning service status and default model |
| `GET` | `/v1/models` | `GATEWAY_API_KEY` | List upstream models (uses `XINGCHI_API_KEY`) |
| `POST` | `/v1/chat/completions` | `GATEWAY_API_KEY` | OpenAI Chat Completions translated to `/v1/responses` |
| `POST` | `/v1/responses` | `GATEWAY_API_KEY` | Responses API passthrough (with `instructions` stripped) |
| `GET` | `/<slug>/v1/models` | `GATEWAY_API_KEY` | List models using keys from group `<slug>` |
| `POST` | `/<slug>/v1/chat/completions` | `GATEWAY_API_KEY` | Chat Completions using group `<slug>` key pool + failover |
| `POST` | `/<slug>/v1/responses` | `GATEWAY_API_KEY` | Responses API using group `<slug>` key pool + failover |
| `GET` | `/admin` | None (API gated) | Single-page admin UI (`404` if `GATEWAY_ADMIN_TOKEN` is unset) |
| `GET`, `POST` | `/admin/api/groups` | `GATEWAY_ADMIN_TOKEN` | List or create key groups |
| `DELETE` | `/admin/api/groups/<slug>` | `GATEWAY_ADMIN_TOKEN` | Delete a key group |
| `POST` | `/admin/api/groups/<slug>/keys` | `GATEWAY_ADMIN_TOKEN` | Validate and add an upstream key to group `<slug>` |
| `DELETE` | `/admin/api/groups/<slug>/keys/<id>` | `GATEWAY_ADMIN_TOKEN` | Remove a key from group `<slug>` |
| `POST` | `/admin/api/groups/<slug>/keys/<id>/reset-cooldown` | `GATEWAY_ADMIN_TOKEN` | Clear cooldown on a key immediately |
| `GET` | `/admin/api/stats` | `GATEWAY_ADMIN_TOKEN` | Usage summary (today, last 7 days by group/model, recent 20) |

## Configuration

All settings are read from environment variables (or `.env` in the working directory):

| Variable | Default | Description |
| --- | --- | --- |
| `XINGCHI_API_KEY` | `""` | Upstream API key for `/v1/...` routes (optional if `GATEWAY_ADMIN_TOKEN` is set or `keys.json` exists) |
| `XINGCHI_BASE_URL` | `https://api.xingchiapi.com` | Upstream base URL |
| `XINGCHI_USER_AGENT` | `codex_cli_rs/0.177.3` | User-Agent sent to upstream |
| `GATEWAY_HOST` | `127.0.0.1` | Bind host |
| `GATEWAY_PORT` | `8789` | Bind port (`1` to `65535`) |
| `GATEWAY_UPSTREAM_TIMEOUT` | `300` | Upstream request timeout in seconds |
| `GATEWAY_SSE_KEEPALIVE_SECONDS` | `15` | Interval in seconds for `: keepalive` SSE comments during upstream silence (`0` disables) |
| `GATEWAY_API_KEY` | `""` | Optional Bearer token required for inference and `/models` routes |
| `GATEWAY_KEYS_FILE` | `keys.json` | Path to multi-key JSON store (`0600` permissions) |
| `GATEWAY_ADMIN_TOKEN` | `""` | Bearer token enabling `/admin` and `/admin/api/*` |
| `GATEWAY_INPUT_COMPACT_MODE` | `fold` | Compaction strategy: `fold` (Smart Folding), `drop` (sliding window), or `off` |
| `GATEWAY_MAX_INPUT_ITEMS` | `90` | Proactive item threshold for agent requests (`0` disables proactive compaction) |
| `GATEWAY_COMPACT_TOOL_MAX_CHARS` | `4000` | Middle-truncation limit per old tool output in folded history (`0` disables) |
| `GATEWAY_COMPACT_MAX_CHARS` | `60000` | Total character budget for the folded transcript (`0` disables) |
| `GATEWAY_PRUNE_TRIGGER_CHARS` | `480000` | Total input character threshold (~120k tokens) before auto-pruning activates (`0` disables threshold) |
| `GATEWAY_PRUNE_PROTECT_CHARS` | `160000` | Recent tool-output character budget kept intact when auto-pruning triggers (`0` disables pruning) |
| `GATEWAY_PRUNE_MIN_RECLAIM_CHARS` | `40000` | Minimum characters saved before bucket-aligned pruning triggers |
| `GATEWAY_PROMPT_CACHE_KEY` | `true` | Send deterministic per-session `prompt_cache_key` and `session_id` header (`off` or `false` disables) |
| `GATEWAY_MAX_REQUEST_BODY` | `16777216` | Maximum inbound request body size in bytes (16 MB; returns `413` if exceeded) |
| `GATEWAY_KEY_COOLDOWN_SECONDS` | `60` | Base cooldown in seconds when a group key hits `429` (`401` uses at least `300s`) |
| `GATEWAY_RATE_LIMIT_RPM` | `0` | Optional inbound rate limit in requests per minute per group/client (`0` disables) |
| `GATEWAY_RATE_LIMIT_BURST` | `0` | Optional token-bucket burst size (`0` auto-sizes from RPM when RPM > 0) |
| `GATEWAY_MAX_CONCURRENT` | `0` | Optional maximum concurrent in-flight inference requests (`0` disables) |
| `GATEWAY_UPSTREAM_429_COOLDOWN` | `30` | Upstream `429` circuit breaker cooldown in seconds; escalates to `120s` on account suspension (`0` disables) |
| `GATEWAY_DEBUG_DUMP` | `false` | Set `1`, `true`, or `yes` to write per-request debug JSON dumps |
| `GATEWAY_DEBUG_DIR` | `<keys_dir>/debug` | Output directory for debug dumps |
| `GATEWAY_DEBUG_MAX_BODY` | `262144` | Max bytes stored per debug dump body (256 KB) |
| `GATEWAY_STATS_FILE` | `<keys_dir>/stats.jsonl` | Path for JSONL usage stats (`off` disables recording) |

## Multi-Key Groups & Failover

Enable the admin UI with `GATEWAY_ADMIN_TOKEN=<long-secret-token>` and visit `http://127.0.0.1:8789/admin`. Keys are stored atomically with `0600` permissions and hot-reloaded on change; the UI and API only expose the last 4 characters.

When a group has multiple keys:
- Requests rotate across healthy keys via round-robin.
- If a key returns `429` or `401`, it is placed in cooldown and the gateway retries the next healthy key in the same group before responding to the client.
- `403` responses are forwarded directly to the client without marking keys unhealthy or triggering failover.
- Cooldowns can be cleared immediately via **Reset** in `/admin`.

## Long Sessions & Tool Calling Reliability

Upstream rejects sessions with `400` (`session_turn_limit_exceeded`) once they exceed its turn/message cap (typically 100 items):

- **Agent-only proactive compaction**: When a request includes `tools` or `function_call` items and exceeds `GATEWAY_MAX_INPUT_ITEMS` (`90`), older items are folded per bucket (~30 items per step) into append-only summary blocks (up to 3 blocks before coalescing) so earlier blocks stay byte-identical for prompt-cache stability while keeping recent turns and `function_call`/`function_call_output` pairs intact.
- **Plain chat preservation**: Conversations without tools are sent unmodified and only trigger a 1x reactive retry if upstream returns `session_turn_limit_exceeded`.
- **Character budget (`GATEWAY_COMPACT_MAX_CHARS`)**: If a folded transcript grows past 60k characters in 200-400+ message sessions, oldest tool outputs are summarized to 1-line placeholders first so early user and assistant messages stay intact.
- **Tool-call integrity**: Orphan `function_call_output` items are converted to safe `user` notes, dangling `function_call` items receive a synthetic output, streaming tool arguments are recovered from `.done` / `output_item.done` / `response.completed` events without duplication, and `finish_reason: "tool_calls"` is preserved on early stream termination.

## Using with 9Router / OmniRoute

- **Base URL**: `http://127.0.0.1:8789/v1` (or `http://127.0.0.1:8789/<slug>/v1` for a key group)
- **Model**: `gpt-6.1-sol`
- **API key**: leave blank, or set to match `GATEWAY_API_KEY` if enabled.

## Deploying with systemd

Clone the repository onto your server, create `.env`, and configure `xingchi-gateway.service.example`:

```bash
git clone https://github.com/Lyravein/xingchi-gateway.git /opt/xingchi-gateway
cd /opt/xingchi-gateway
cp .env.example .env
# Edit .env, then install and start the systemd unit
```

Updating an existing git-cloned deployment:

```bash
git -C /opt/xingchi-gateway pull --ff-only && systemctl --user restart xingchi-gateway.service
```

Key runtime events are logged to `stderr` (`journalctl`): `COMPACT proactive|reactive ...`, `PRUNE ...`, `RETRY ...`, `FAILOVER ...`, `RATE_LIMIT ...`, `CONCURRENCY_LIMIT ...`, `CIRCUIT_OPEN ...`, `STREAM_RETRY ...`, `STREAM_FINISH ...`, and `STREAM_INCOMPLETE ... reason=...`.

## Debug Dump & Usage Statistics

- **Debug dumps** (`GATEWAY_DEBUG_DUMP=1`): Writes `<id>-inbound.json`, `<id>-upstream.json`, and `<id>-response.json` (`0600`) for each request, even when upstream returns `4xx`/`5xx`. Secrets are never written. Disable after debugging.
- **Usage stats** (`stats.jsonl`): Appends one JSONL record per completed request (including `compacted` item count and upstream `cached_tokens`), rotates to `stats.jsonl.1` at 5 MB, and aggregates both files for `GET /admin/api/stats` and the `/admin` Usage tables.

## Development & Testing

Architecture overview and module boundaries are documented in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

Run the full stdlib test suite:

```bash
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost python3 -m unittest discover -s tests -t . -v
```

## Security Notes

- Upstream injects a ~18k-token Codex `instructions` prompt per session; the gateway always strips `instructions` before returning responses to clients.
- `.env`, `keys.json`, `stats.jsonl*`, and `debug/` are excluded in `.gitignore` and must never be committed.

## License

MIT, see [LICENSE](LICENSE).
