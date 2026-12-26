# Codex Upstream Headers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make upstream Responses requests emulate the HTTP identity and streaming headers used by Codex CLI.

**Architecture:** Keep network I/O in `upstream.py` and environment parsing in `config.py`. Add originator and beta-header settings to `GatewayConfig`, derive the default Codex User-Agent in one helper, and let `upstream_headers()` select Accept based on the JSON request body.

**Tech Stack:** Python 3 stdlib, unittest

**Spec:** `docs/superpowers/specs/2026-12-26-codex-upstream-headers-design.md`

## Global Constraints

- Python 3.10 or newer; no new runtime dependency.
- Preserve existing `Authorization`, `Content-Type`, `User-Agent`, and `session_id` behavior.
- Default originator is `codex_cli_rs`.
- Default OpenAI-Beta value is `responses=experimental`; `off`, `0`, `false`, `no`, or an empty value disables it.
- Streaming request bodies with `stream: true` send `Accept: text/event-stream`; all other requests send `Accept: application/json`.
- Explicit `XINGCHI_USER_AGENT` overrides the generated Codex User-Agent.

## Review Focus

- Malformed or non-object JSON bodies must not break header generation. Test `upstream_headers(..., body=b"not-json")` with `Accept: application/json`.
- CR/LF or whitespace in env header values must be rejected or trimmed rather than passed to the HTTP stack. Test `originator="  codex_cli_rs  "` and `openai_beta=" off "`.
- Stream false or stream omitted must remain JSON. Test a body with `{"stream": false}` and a body without `stream`.
- Explicit empty UA env must fall back to generated Codex UA. Test `create_config(user_agent="")`.
- Existing session_id and bearer behavior must remain unchanged. Existing test `test_80_upstream_receives_deterministic_session_id_header` plus `test_2_upstream_headers` pin this behavior.

---

### Task 1: Add Codex header configuration tests

**Files:**
- Modify: `tests/test_translate_proxy.py:168-190`
- Test: `tests/test_translate_proxy.py`

**Interfaces:**
- Consumes: `GatewayConfig`
- Produces: `originator: str` and `openai_beta: str` fields on `GatewayConfig`

- [ ] **Step 1: Add failing assertions for originator, streaming Accept, and OpenAI-Beta**

In `test_2_upstream_headers`, assert the upstream headers include:

```python
self.assertEqual(headers.get("originator"), "codex_cli_rs")
self.assertEqual(headers.get("Accept"), "application/json")
self.assertEqual(headers.get("OpenAI-Beta"), "responses=experimental")
```

- [ ] **Step 2: Run the test and verify it fails**

Run: `NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost python3 -m unittest tests.test_translate_proxy.GatewayProxyTests.test_2_upstream_headers -v`

Expected: FAIL because `originator`, `Accept`, and `OpenAI-Beta` are absent.

- [ ] **Step 3: Implement only the minimal configuration fields and header additions needed by the test**

- [ ] **Step 4: Run the test and verify it passes**

Run: the command from Step 2.

Expected: PASS.

### Task 2: Add streaming Accept and header disable tests

**Files:**
- Modify: `tests/test_translate_proxy.py`
- Modify: `tests/test_upstream_pool.py`

**Interfaces:**
- Consumes: `upstream_headers(config, api_key=None, session_id=None, body=None)`
- Produces: streaming and non-streaming Accept values plus optional beta header

- [ ] **Step 1: Add failing streaming test**

Create or extend a test that sends `POST /v1/chat/completions` with `{"stream": true}` and asserts the upstream request header `Accept` equals `text/event-stream`.

- [ ] **Step 2: Add failing disable test**

Create a test using `create_config(openai_beta="off")` or `XINGCHI_OPENAI_BETA=off` and assert `upstream_headers()` omits `OpenAI-Beta`.

- [ ] **Step 3: Run both tests and verify they fail for the missing behavior**

Run: focused unittest command for the two tests.

Expected: FAIL.

- [ ] **Step 4: Implement body-aware Accept selection and beta disable parsing**

- [ ] **Step 5: Run both tests and verify they pass**

Run: focused unittest command.

Expected: PASS.

### Task 3: Add generated Codex User-Agent tests

**Files:**
- Modify: `tests/test_translate_proxy.py`
- Modify: `tests/test_upstream_pool.py`

**Interfaces:**
- Produces: `codex_cli_rs/0.177.3 (<OS> <version>; <arch>) <terminal>` when no explicit UA is configured.

- [ ] **Step 1: Add failing test for generated default User-Agent**

Assert `headers.get("User-Agent")` starts with `codex_cli_rs/0.177.3 (` and contains one terminal token from `TERM_PROGRAM`, `TERM`, or `unknown`, according to environment.

- [ ] **Step 2: Add failing test for explicit UA override**

Assert `create_config(user_agent="custom-agent/1.0")` produces exactly `custom-agent/1.0` in `upstream_headers()`.

- [ ] **Step 3: Run focused tests and verify they fail only for missing generated behavior**

Expected: FAIL before implementation.

- [ ] **Step 4: Implement generated UA helper and explicit override precedence**

- [ ] **Step 5: Run focused tests and verify they pass**

Expected: PASS.

### Task 4: Add malformed and edge-case tests

**Files:**
- Modify: `tests/test_upstream_pool.py`

**Interfaces:**
- Consumes: bytes or `dict` request body and header environment values
- Produces: safe `Accept` and optional header values

- [ ] **Step 1: Add failing tests for malformed JSON and non-streaming bodies**

Assert malformed JSON and `stream: false` produce `Accept: application/json`.

- [ ] **Step 2: Add failing test for whitespace and disabled beta values**

Assert `originator="  codex_cli_rs  "` becomes `codex_cli_rs`, and `openai_beta=" off "` omits `OpenAI-Beta`.

- [ ] **Step 3: Run focused tests and verify red state**

Expected: FAIL.

- [ ] **Step 4: Implement normalization and malformed-body handling**

- [ ] **Step 5: Run focused tests and verify pass**

Expected: PASS.

### Task 5: Update documentation and configuration example

**Files:**
- Modify: `.env.example`
- Modify: `README.md:99-115`

- [ ] **Step 1: Document `XINGCHI_ORIGINATOR`, `XINGCHI_OPENAI_BETA`, and generated `XINGCHI_USER_AGENT` behavior**

- [ ] **Step 2: Verify no secret or credential value is introduced**

- [ ] **Step 3: Run full suite**

Run: `NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost python3 -m unittest discover -s tests -t . -v`

Expected: all tests pass.

- [ ] **Step 4: Review diff**

Run: `git diff --stat && git diff -- .env.example README.md docs xingchi_gateway tests`

Expected: changes are limited to config, upstream headers, tests, and docs.
