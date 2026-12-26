"""Gateway configuration loaded from environment variables and .env.

Loads environment values, applies defaults, and validates bounds.
Does not open network connections or start the server.
"""

from __future__ import annotations

import math
import os
import platform
from dataclasses import dataclass, field

DEFAULT_BASE_URL = "https://api.xingchiapi.com"
DEFAULT_CODEX_VERSION = "0.177.3"
DEFAULT_USER_AGENT = f"codex_cli_rs/{DEFAULT_CODEX_VERSION}"
DEFAULT_ORIGINATOR = "codex_cli_rs"
DEFAULT_OPENAI_BETA = "responses=experimental"
DEFAULT_MODEL = "gpt-6.1-sol"
DEFAULT_DEBUG_MAX_BODY = 262144
DEFAULT_MAX_INPUT_ITEMS = 90
DEFAULT_INPUT_COMPACT_MODE = "off"
VALID_COMPACT_MODES = {"fold", "drop", "off"}
DEFAULT_COMPACT_TOOL_MAX_CHARS = 4000
DEFAULT_COMPACT_MAX_CHARS = 60000
DEFAULT_MAX_REQUEST_BODY = 16 * 1024 * 1024
DEFAULT_KEY_COOLDOWN_SECONDS = 60.0
DEFAULT_SSE_KEEPALIVE_SECONDS = 15.0
DEFAULT_PRUNE_TRIGGER_CHARS = 480000
DEFAULT_PRUNE_PROTECT_CHARS = 160000
DEFAULT_PRUNE_MIN_RECLAIM_CHARS = 40000
DEFAULT_RATE_LIMIT_RPM = 0
DEFAULT_RATE_LIMIT_BURST = 0
DEFAULT_MAX_CONCURRENT = 0
DEFAULT_UPSTREAM_429_COOLDOWN = 30.0
_TRUE_VALUES = {"1", "true", "yes"}
_FALSE_VALUES = {"0", "false", "no", "off"}


def _is_valid_header_value(value: str) -> bool:
    return all(0x20 <= ord(ch) <= 0xFF and ord(ch) != 0x7F for ch in value)


def _normalize_header_value(value: str | None, default: str) -> str:
    if value is None:
        return default
    normalized = str(value).strip()
    if not normalized or not _is_valid_header_value(normalized):
        return default
    return normalized


def _normalize_optional_header(value: str | None, default: str) -> str:
    if value is None:
        return default
    normalized = str(value).strip()
    if not normalized or normalized.lower() in _FALSE_VALUES:
        return ""
    if not _is_valid_header_value(normalized):
        return default
    return normalized


def _safe_platform_component(value: str, default: str) -> str:
    value = str(value)
    if not _is_valid_header_value(value):
        return default
    normalized = value.strip()
    return normalized or default


def _terminal_token() -> str:
    program = _safe_platform_component(os.environ.get("TERM_PROGRAM", ""), "")
    if program:
        version = _safe_platform_component(os.environ.get("TERM_PROGRAM_VERSION", ""), "")
        return f"{program}/{version}" if version else program
    return _safe_platform_component(os.environ.get("TERM", ""), "unknown")


def default_codex_user_agent() -> str:
    os_name = _safe_platform_component(platform.system(), "Unknown")
    os_version = _safe_platform_component(platform.release(), "unknown")
    arch = _safe_platform_component(platform.machine(), "unknown")
    return (
        f"codex_cli_rs/{DEFAULT_CODEX_VERSION} "
        f"({os_name} {os_version}; {arch}) {_terminal_token()}"
    )


def _normalize_user_agent(value: str | None) -> str:
    if value is None:
        return default_codex_user_agent()
    normalized = str(value).strip()
    if not normalized or not _is_valid_header_value(normalized):
        return default_codex_user_agent()
    return normalized


@dataclass(frozen=True)
class GatewayConfig:
    api_key: str
    base_url: str = DEFAULT_BASE_URL
    user_agent: str = field(default_factory=default_codex_user_agent)
    host: str = "127.0.0.1"
    port: int = 8789
    upstream_timeout: float = 300.0
    gateway_api_key: str = ""
    keys_file: str = "keys.json"
    admin_token: str = ""
    debug_dump: bool = False
    debug_dir: str = ""
    debug_max_body: int = DEFAULT_DEBUG_MAX_BODY
    stats_file: str = ""
    max_input_items: int = DEFAULT_MAX_INPUT_ITEMS
    input_compact_mode: str = DEFAULT_INPUT_COMPACT_MODE
    compact_tool_max_chars: int = DEFAULT_COMPACT_TOOL_MAX_CHARS
    compact_max_chars: int = DEFAULT_COMPACT_MAX_CHARS
    max_request_body: int = DEFAULT_MAX_REQUEST_BODY
    key_cooldown_seconds: float = DEFAULT_KEY_COOLDOWN_SECONDS
    sse_keepalive_seconds: float = DEFAULT_SSE_KEEPALIVE_SECONDS
    prune_trigger_chars: int = DEFAULT_PRUNE_TRIGGER_CHARS
    prune_protect_chars: int = DEFAULT_PRUNE_PROTECT_CHARS
    prune_min_reclaim_chars: int = DEFAULT_PRUNE_MIN_RECLAIM_CHARS
    prompt_cache_key_enabled: bool = True
    rate_limit_rpm: int = DEFAULT_RATE_LIMIT_RPM
    rate_limit_burst: int = DEFAULT_RATE_LIMIT_BURST
    max_concurrent: int = DEFAULT_MAX_CONCURRENT
    upstream_429_cooldown: float = DEFAULT_UPSTREAM_429_COOLDOWN
    originator: str = DEFAULT_ORIGINATOR
    openai_beta: str = DEFAULT_OPENAI_BETA


def load_dotenv(path: str = ".env") -> None:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            lines = handle.readlines()
    except (FileNotFoundError, IsADirectoryError, OSError):
        return

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def _validate_port(port: int) -> int:
    if port < 1 or port > 65535:
        raise ValueError("GATEWAY_PORT must be between 1 and 65535")
    return port


def _validate_timeout(timeout: float) -> float:
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("GATEWAY_UPSTREAM_TIMEOUT must be greater than zero")
    return timeout


def _normalize_base_url(value: str) -> str:
    return value.rstrip("/") or DEFAULT_BASE_URL


def _sibling_path(keys_file: str, name: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(keys_file)), name)

def _resolve_debug_dir(value: str | None, keys_file: str) -> str:
    if value is None:
        value = os.environ.get("GATEWAY_DEBUG_DIR", "")
    return value.strip() or _sibling_path(keys_file, "debug")

def _resolve_stats_file(value: str | None, keys_file: str) -> str:
    if value is None:
        value = os.environ.get("GATEWAY_STATS_FILE", "")
    value = value.strip()
    if not value:
        return _sibling_path(keys_file, "stats.jsonl")
    return "" if value.lower() == "off" else value

def _env_flag(explicit: bool | None, name: str) -> bool:
    if explicit is not None:
        return bool(explicit)
    return os.environ.get(name, "").strip().lower() in _TRUE_VALUES


def _env_flag_default_true(explicit: bool | None, name: str) -> bool:
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(name, "").strip().lower()
    return raw not in _FALSE_VALUES if raw else True

def _env_positive_int(explicit, name: str, default: int) -> int:
    raw = explicit if explicit is not None else os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return value


def _env_non_negative_int(explicit, name: str, default: int) -> int:
    raw = explicit if explicit is not None else os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value < 0:
        raise ValueError(f"{name} must be zero or greater")
    return value


def _env_non_negative_float(explicit, name: str, default: float) -> float:
    raw = explicit if explicit is not None else os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if value < 0:
        raise ValueError(f"{name} must be zero or greater")
    return value


def _env_compact_mode(explicit: str | None) -> str:
    raw = (
        os.environ.get("GATEWAY_INPUT_COMPACT_MODE", DEFAULT_INPUT_COMPACT_MODE)
        if explicit is None
        else explicit
    )
    mode = str(raw).strip().lower() or DEFAULT_INPUT_COMPACT_MODE
    if mode not in VALID_COMPACT_MODES:
        raise ValueError(
            "GATEWAY_INPUT_COMPACT_MODE must be fold, drop, or off"
        )
    return mode


def _require_api_key(api_key: str, admin_token: str, keys_file: str) -> None:
    if api_key.strip():
        return
    if admin_token.strip() or os.path.exists(keys_file):
        return
    raise ValueError("XINGCHI_API_KEY is required")


def config_from_env() -> GatewayConfig:
    api_key = os.environ.get("XINGCHI_API_KEY", "").strip()
    keys_file = os.environ.get("GATEWAY_KEYS_FILE", "keys.json").strip() or "keys.json"
    admin_token = os.environ.get("GATEWAY_ADMIN_TOKEN", "").strip()
    _require_api_key(api_key, admin_token, keys_file)

    base_url = os.environ.get("XINGCHI_BASE_URL", DEFAULT_BASE_URL).strip()
    if not base_url:
        base_url = DEFAULT_BASE_URL
    base_url = base_url.rstrip("/")

    user_agent = _normalize_user_agent(os.environ.get("XINGCHI_USER_AGENT"))

    host = os.environ.get("GATEWAY_HOST", "127.0.0.1").strip() or "127.0.0.1"

    try:
        port = int(os.environ.get("GATEWAY_PORT", "8789"))
    except ValueError as exc:
        raise ValueError("GATEWAY_PORT must be an integer") from exc
    _validate_port(port)

    try:
        upstream_timeout = float(os.environ.get("GATEWAY_UPSTREAM_TIMEOUT", "300"))
    except ValueError as exc:
        raise ValueError("GATEWAY_UPSTREAM_TIMEOUT must be a number") from exc
    _validate_timeout(upstream_timeout)

    gateway_api_key = os.environ.get("GATEWAY_API_KEY", "").strip()

    return GatewayConfig(
        api_key=api_key,
        base_url=base_url,
        user_agent=user_agent,
        host=host,
        port=port,
        upstream_timeout=upstream_timeout,
        gateway_api_key=gateway_api_key,
        keys_file=keys_file,
        admin_token=admin_token,
        debug_dump=_env_flag(None, "GATEWAY_DEBUG_DUMP"),
        debug_dir=_resolve_debug_dir(None, keys_file),
        debug_max_body=_env_positive_int(
            None, "GATEWAY_DEBUG_MAX_BODY", DEFAULT_DEBUG_MAX_BODY
        ),
        stats_file=_resolve_stats_file(None, keys_file),
        max_input_items=_env_non_negative_int(
            None, "GATEWAY_MAX_INPUT_ITEMS", DEFAULT_MAX_INPUT_ITEMS
        ),
        input_compact_mode=_env_compact_mode(None),
        compact_tool_max_chars=_env_non_negative_int(
            None, "GATEWAY_COMPACT_TOOL_MAX_CHARS", DEFAULT_COMPACT_TOOL_MAX_CHARS
        ),
        compact_max_chars=_env_non_negative_int(
            None, "GATEWAY_COMPACT_MAX_CHARS", DEFAULT_COMPACT_MAX_CHARS
        ),
        max_request_body=_env_positive_int(
            None, "GATEWAY_MAX_REQUEST_BODY", DEFAULT_MAX_REQUEST_BODY
        ),
        key_cooldown_seconds=_env_non_negative_float(
            None, "GATEWAY_KEY_COOLDOWN_SECONDS", DEFAULT_KEY_COOLDOWN_SECONDS
        ),
        sse_keepalive_seconds=_env_non_negative_float(
            None, "GATEWAY_SSE_KEEPALIVE_SECONDS", DEFAULT_SSE_KEEPALIVE_SECONDS
        ),
        prune_trigger_chars=_env_non_negative_int(
            None, "GATEWAY_PRUNE_TRIGGER_CHARS", DEFAULT_PRUNE_TRIGGER_CHARS
        ),
        prune_protect_chars=_env_non_negative_int(
            None, "GATEWAY_PRUNE_PROTECT_CHARS", DEFAULT_PRUNE_PROTECT_CHARS
        ),
        prune_min_reclaim_chars=_env_non_negative_int(
            None,
            "GATEWAY_PRUNE_MIN_RECLAIM_CHARS",
            DEFAULT_PRUNE_MIN_RECLAIM_CHARS,
        ),
        prompt_cache_key_enabled=_env_flag_default_true(
            None, "GATEWAY_PROMPT_CACHE_KEY"
        ),
        rate_limit_rpm=_env_non_negative_int(
            None, "GATEWAY_RATE_LIMIT_RPM", DEFAULT_RATE_LIMIT_RPM
        ),
        rate_limit_burst=_env_non_negative_int(
            None, "GATEWAY_RATE_LIMIT_BURST", DEFAULT_RATE_LIMIT_BURST
        ),
        max_concurrent=_env_non_negative_int(
            None, "GATEWAY_MAX_CONCURRENT", DEFAULT_MAX_CONCURRENT
        ),
        upstream_429_cooldown=_env_non_negative_float(
            None, "GATEWAY_UPSTREAM_429_COOLDOWN", DEFAULT_UPSTREAM_429_COOLDOWN
        ),
        originator=_normalize_header_value(
            os.environ.get("XINGCHI_ORIGINATOR"), DEFAULT_ORIGINATOR
        ),
        openai_beta=_normalize_optional_header(
            os.environ.get("XINGCHI_OPENAI_BETA"), DEFAULT_OPENAI_BETA
        ),
    )


def _env_port(explicit: int | None) -> int:
    if explicit is None:
        try:
            port = int(os.environ.get("GATEWAY_PORT", "8789"))
        except ValueError as exc:
            raise ValueError("GATEWAY_PORT must be an integer") from exc
    else:
        port = int(explicit)
    return _validate_port(port)


def _env_timeout(explicit: float | None) -> float:
    if explicit is None:
        try:
            timeout = float(os.environ.get("GATEWAY_UPSTREAM_TIMEOUT", "300"))
        except ValueError as exc:
            raise ValueError("GATEWAY_UPSTREAM_TIMEOUT must be a number") from exc
    else:
        timeout = float(explicit)
    return _validate_timeout(timeout)


def _env_value(explicit: str | None, name: str, default: str) -> str:
    if explicit is None:
        return os.environ.get(name, default)
    return explicit


def create_config(
    api_key: str | None = None,
    base_url: str | None = None,
    user_agent: str | None = None,
    host: str | None = None,
    port: int | None = None,
    upstream_timeout: float | None = None,
    gateway_api_key: str | None = None,
    keys_file: str | None = None,
    admin_token: str | None = None,
    debug_dump: bool | None = None,
    debug_dir: str | None = None,
    debug_max_body: int | None = None,
    stats_file: str | None = None,
    max_input_items: int | None = None,
    input_compact_mode: str | None = None,
    compact_tool_max_chars: int | None = None,
    compact_max_chars: int | None = None,
    max_request_body: int | None = None,
    key_cooldown_seconds: float | None = None,
    sse_keepalive_seconds: float | None = None,
    prune_trigger_chars: int | None = None,
    prune_protect_chars: int | None = None,
    prune_min_reclaim_chars: int | None = None,
    prompt_cache_key_enabled: bool | None = None,
    rate_limit_rpm: int | None = None,
    rate_limit_burst: int | None = None,
    max_concurrent: int | None = None,
    upstream_429_cooldown: float | None = None,
    originator: str | None = None,
    openai_beta: str | None = None,
) -> GatewayConfig:
    env_api_key = os.environ.get("XINGCHI_API_KEY", "")
    resolved_api_key = (env_api_key if api_key is None else api_key).strip()
    resolved_keys_file = (
        os.environ.get("GATEWAY_KEYS_FILE", "keys.json").strip() or "keys.json"
        if keys_file is None
        else keys_file.strip() or "keys.json"
    )
    resolved_admin_token = (
        os.environ.get("GATEWAY_ADMIN_TOKEN", "").strip()
        if admin_token is None
        else admin_token.strip()
    )
    _require_api_key(resolved_api_key, resolved_admin_token, resolved_keys_file)

    return GatewayConfig(
        api_key=resolved_api_key,
        base_url=_normalize_base_url(
            _env_value(base_url, "XINGCHI_BASE_URL", DEFAULT_BASE_URL).strip()
        ),
        user_agent=_normalize_user_agent(
            _env_value(user_agent, "XINGCHI_USER_AGENT", "")
        ),
        host=_env_value(host, "GATEWAY_HOST", "127.0.0.1").strip()
        or "127.0.0.1",
        port=_env_port(port),
        upstream_timeout=_env_timeout(upstream_timeout),
        gateway_api_key=(
            os.environ.get("GATEWAY_API_KEY", "").strip()
            if gateway_api_key is None
            else gateway_api_key.strip()
        ),
        keys_file=resolved_keys_file,
        admin_token=resolved_admin_token,
        debug_dump=_env_flag(debug_dump, "GATEWAY_DEBUG_DUMP"),
        debug_dir=_resolve_debug_dir(debug_dir, resolved_keys_file),
        debug_max_body=_env_positive_int(
            debug_max_body, "GATEWAY_DEBUG_MAX_BODY", DEFAULT_DEBUG_MAX_BODY
        ),
        stats_file=_resolve_stats_file(stats_file, resolved_keys_file),
        max_input_items=_env_non_negative_int(
            max_input_items, "GATEWAY_MAX_INPUT_ITEMS", DEFAULT_MAX_INPUT_ITEMS
        ),
        input_compact_mode=_env_compact_mode(input_compact_mode),
        compact_tool_max_chars=_env_non_negative_int(
            compact_tool_max_chars,
            "GATEWAY_COMPACT_TOOL_MAX_CHARS",
            DEFAULT_COMPACT_TOOL_MAX_CHARS,
        ),
        compact_max_chars=_env_non_negative_int(
            compact_max_chars,
            "GATEWAY_COMPACT_MAX_CHARS",
            DEFAULT_COMPACT_MAX_CHARS,
        ),
        max_request_body=_env_positive_int(
            max_request_body,
            "GATEWAY_MAX_REQUEST_BODY",
            DEFAULT_MAX_REQUEST_BODY,
        ),
        key_cooldown_seconds=_env_non_negative_float(
            key_cooldown_seconds,
            "GATEWAY_KEY_COOLDOWN_SECONDS",
            DEFAULT_KEY_COOLDOWN_SECONDS,
        ),
        sse_keepalive_seconds=_env_non_negative_float(
            sse_keepalive_seconds,
            "GATEWAY_SSE_KEEPALIVE_SECONDS",
            DEFAULT_SSE_KEEPALIVE_SECONDS,
        ),
        prune_trigger_chars=_env_non_negative_int(
            prune_trigger_chars,
            "GATEWAY_PRUNE_TRIGGER_CHARS",
            DEFAULT_PRUNE_TRIGGER_CHARS,
        ),
        prune_protect_chars=_env_non_negative_int(
            prune_protect_chars,
            "GATEWAY_PRUNE_PROTECT_CHARS",
            DEFAULT_PRUNE_PROTECT_CHARS,
        ),
        prune_min_reclaim_chars=_env_non_negative_int(
            prune_min_reclaim_chars,
            "GATEWAY_PRUNE_MIN_RECLAIM_CHARS",
            DEFAULT_PRUNE_MIN_RECLAIM_CHARS,
        ),
        prompt_cache_key_enabled=_env_flag_default_true(
            prompt_cache_key_enabled, "GATEWAY_PROMPT_CACHE_KEY"
        ),
        rate_limit_rpm=_env_non_negative_int(
            rate_limit_rpm, "GATEWAY_RATE_LIMIT_RPM", DEFAULT_RATE_LIMIT_RPM
        ),
        rate_limit_burst=_env_non_negative_int(
            rate_limit_burst, "GATEWAY_RATE_LIMIT_BURST", DEFAULT_RATE_LIMIT_BURST
        ),
        max_concurrent=_env_non_negative_int(
            max_concurrent, "GATEWAY_MAX_CONCURRENT", DEFAULT_MAX_CONCURRENT
        ),
        upstream_429_cooldown=_env_non_negative_float(
            upstream_429_cooldown,
            "GATEWAY_UPSTREAM_429_COOLDOWN",
            DEFAULT_UPSTREAM_429_COOLDOWN,
        ),
        originator=_normalize_header_value(
            originator if originator is not None
            else os.environ.get("XINGCHI_ORIGINATOR"),
            DEFAULT_ORIGINATOR,
        ),
        openai_beta=_normalize_optional_header(
            openai_beta if openai_beta is not None
            else os.environ.get("XINGCHI_OPENAI_BETA"),
            DEFAULT_OPENAI_BETA,
        ),
    )
