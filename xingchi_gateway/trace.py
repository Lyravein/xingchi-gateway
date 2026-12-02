"""Observasi request, debug dump, dan pencatatan statistik usage.

Menyediakan RequestTrace, helper _tokens, dan TraceMixin untuk ProxyMixin.
Tidak menyentuh jaringan dan tidak menulis respons ke socket client.
"""

from __future__ import annotations

import time

from . import debugdump, stats


def _tokens(usage, prompt_key: str, completion_key: str):
    if not isinstance(usage, dict):
        return None, None
    prompt = usage.get(prompt_key)
    completion = usage.get(completion_key)
    return (
        prompt if isinstance(prompt, int) and not isinstance(prompt, bool) else None,
        completion if isinstance(completion, int) and not isinstance(completion, bool) else None,
    )


def _cached_tokens(usage) -> int | None:
    if not isinstance(usage, dict):
        return None
    for detail_key in ("input_tokens_details", "prompt_tokens_details"):
        details = usage.get(detail_key)
        if isinstance(details, dict):
            cached = details.get("cached_tokens")
            if isinstance(cached, int) and not isinstance(cached, bool):
                return cached
    return None


class RequestTrace:
    """State observasi satu request model: konteks rute, id dump, waktu, token."""

    def __init__(self, config, context: dict):
        self.config = config
        self.context = context
        self.dump_id = (
            debugdump.new_dump_id() if debugdump.dump_enabled(config) else ""
        )
        self.max_body = debugdump.max_body(config)
        self.sse = (
            debugdump.StreamAccumulator(self.max_body) if self.dump_id else None
        )
        self.started = time.monotonic()
        self.model = ""
        self.stream = False
        self.prompt_tokens = None
        self.completion_tokens = None
        self.cached_tokens = None
        self.compacted = 0


class TraceMixin:
    """Mixin observasi request untuk dump debug dan statistik usage."""

    def request_context(self, endpoint: str) -> dict:
        context = getattr(self, "_proxy_context", None)
        if not isinstance(context, dict):
            context = {}
        label = context.get("key_label")
        return {
            "group": context.get("group") or "default",
            "key_label": label if isinstance(label, str) else "env",
            "endpoint": context.get("endpoint") or endpoint,
            "route": self.request_path(),
        }

    def start_trace(self, endpoint: str) -> RequestTrace:
        return RequestTrace(self.config, self.request_context(endpoint))

    def finish_trace(self, trace: RequestTrace) -> None:
        duration = time.monotonic() - trace.started
        stats.record(
            trace.config,
            {
                "ts": debugdump.utc_now(),
                "route": trace.context["route"],
                "group": trace.context["group"],
                "endpoint": trace.context["endpoint"],
                "model": trace.model,
                "status": getattr(self, "_response_status", None),
                "stream": trace.stream,
                "duration_ms": int(duration * 1000),
                "prompt_tokens": trace.prompt_tokens,
                "completion_tokens": trace.completion_tokens,
                "cached_tokens": trace.cached_tokens,
                "compacted": trace.compacted,
                "key_label": trace.context["key_label"],
            },
        )

    def dump_inbound(self, trace: RequestTrace, raw_body: bytes) -> None:
        if not trace.dump_id:
            return
        body, truncated = debugdump.body_field(raw_body, trace.max_body)
        payload = {
            "ts": debugdump.utc_now(),
            "route": trace.context["route"],
            "endpoint": trace.context["endpoint"],
            "model": trace.model,
            "body": body,
        }
        if truncated:
            payload["truncated"] = True
        debugdump.write_dump(trace.config, trace.dump_id, "inbound", payload)

    def dump_upstream(
        self, trace: RequestTrace, api_key: str | None, path: str, raw: bytes
    ) -> None:
        if not trace.dump_id:
            return
        secret = trace.config.api_key if api_key is None else api_key
        body, truncated = debugdump.body_field(raw, trace.max_body)
        payload = {
            "ts": debugdump.utc_now(),
            "route": trace.context["route"],
            "endpoint": trace.context["endpoint"],
            "model": trace.model,
            "key_label": trace.context["key_label"],
            "key_last4": secret[-4:] if isinstance(secret, str) else "",
            "path": path,
            "body": body,
        }
        if truncated:
            payload["truncated"] = True
        debugdump.write_dump(trace.config, trace.dump_id, "upstream", payload)

    def dump_response(
        self,
        trace: RequestTrace,
        body=None,
        stream: bool = False,
        truncated: bool = False,
        status: int | None = None,
    ) -> None:
        if not trace.dump_id:
            return
        if stream and trace.sse is not None:
            body = trace.sse.text()
            truncated = trace.sse.truncated
        payload = {
            "ts": debugdump.utc_now(),
            "route": trace.context["route"],
            "endpoint": trace.context["endpoint"],
            "status": (
                status
                if status is not None
                else getattr(self, "_response_status", None)
            ),
            "stream": stream,
            "body": body,
        }
        if truncated:
            payload["truncated"] = True
        debugdump.write_dump(trace.config, trace.dump_id, "response", payload)

    def dump_body(self, trace: RequestTrace, raw: bytes):
        if not trace.dump_id:
            return None, False
        return debugdump.body_field(raw, trace.max_body)

    def accumulate_sse(self, trace: RequestTrace, data: str) -> None:
        if trace.sse is not None:
            trace.sse.add(data)

    def capture_stream_usage(self, trace: RequestTrace, event: dict) -> None:
        nested = event.get("response")
        if not isinstance(nested, dict):
            nested = event
        usage = nested.get("usage")
        if isinstance(usage, dict):
            trace.prompt_tokens, trace.completion_tokens = _tokens(
                usage, "input_tokens", "output_tokens"
            )
            trace.cached_tokens = _cached_tokens(usage)
