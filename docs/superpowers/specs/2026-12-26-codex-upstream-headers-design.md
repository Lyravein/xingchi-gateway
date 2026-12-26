# Codex-style upstream headers design

## Intent

Make `xingchi-gateway` send the HTTP headers that Codex CLI clients normally send to `api.xingchiapi.com`, so upstream accepts gateway traffic as a coding client.

## Goals

- Send `originator: codex_cli_rs` on every upstream request.
- Send `Accept: text/event-stream` when the upstream Responses request has `stream: true`, and `Accept: application/json` otherwise.
- Send `OpenAI-Beta: responses=experimental` by default.
- Keep sending `Authorization: Bearer <key>`, `Content-Type: application/json`, and `session_id` paired with `prompt_cache_key`.
- Generate the default `User-Agent` in Codex CLI format: `codex_cli_rs/<version> (<OS> <OS version>; <arch>) <terminal>`.
- Keep every new value configurable through environment variables so deployments can override or disable it.

## Non-goals

- Emulating Codex CLI WebSocket transport, beta websocket headers, turn-state routing, or attestation headers.
- Parsing `~/.codex/config.toml` inside the gateway.
- Changing inbound client authentication or request translation.

## Approaches considered

1. Hardcode the additional headers and a fixed User-Agent. Smallest diff, but cannot adapt to upstream changes or disable `OpenAI-Beta`.
2. Configurable defaults with a dynamically generated User-Agent (chosen). Adds small config fields and header tests while keeping the existing env-driven configuration style.
3. Full Codex transport emulation including websocket-only headers. Rejected because the gateway only uses HTTP POST `/v1/responses` and does not need the extra surface.

## Design

- `config.py`:
  - Add `originator` (`XINGCHI_ORIGINATOR`, default `codex_cli_rs`) and `openai_beta` (`XINGCHI_OPENAI_BETA`, default `responses=experimental`; `off` or empty disables the header).
  - Build the default User-Agent from `DEFAULT_CODEX_VERSION`, `platform.system()`, `platform.release()`, `platform.machine()`, and terminal environment (`TERM_PROGRAM` with optional version, else `TERM`, else `unknown`). An explicit `XINGCHI_USER_AGENT` still wins.
- `upstream.py`:
  - `upstream_headers` adds `Accept`, `originator`, and optional `OpenAI-Beta`.
  - `open_upstream` inspects the JSON body for `stream: true` when no explicit streaming flag is passed, so streaming retries and translated chat streams get `Accept: text/event-stream` automatically.
- `README.md` and `.env.example`: document the new variables and default UA format.
- Tests: cover default headers, streaming vs non-streaming `Accept`, GA-style User-Agent format and overrides, and disabling `OpenAI-Beta`.

## Edge cases

- Non-JSON or GET upstream requests use `Accept: application/json`.
- Header values are stripped of CR/LF before use.
- If `XINGCHI_USER_AGENT` is set to an empty value, fall back to the generated default.
