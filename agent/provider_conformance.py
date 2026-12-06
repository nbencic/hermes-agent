"""Provider conformance matrix and structured error taxonomy.

Two joined datasets, both grounded in recorded evidence rather than memory:

1. ``PROVIDER_MATRIX`` — per-provider feature facts (temperature contract,
   max_tokens field name, thinking mode, tool calls, streaming usage, image
   parts). Every non-``unknown`` field carries an ``evidence`` string naming
   how it was established (a live probe, a recorded error body, a docs page,
   or a code path). A field with no evidence stays ``unknown``.

2. ``ACTION_TABLE`` + :func:`conformance_action` — recovery decisions keyed on
   the *structured* error body (``status``/``code``/``param``/``type``), not on
   substrings of the message text. Unknown shapes return ``None`` so callers
   keep their existing behaviour: this module only ever adds a decision where
   the evidence justifies one.

Decisions are logged (``provider-conformance:`` prefix) so a later session can
reconstruct why a retry/strip/abort happened from the logs alone.

Recording a new fact
--------------------
Add the entry to ``PROVIDER_MATRIX`` (or the action table) with an
``evidence`` string that a future reader can check: the log file + session id,
the exact error body, the docs URL, or ``probe: <command>``. Never fill a
field from assumption — leave it ``unknown`` instead.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

logger = logging.getLogger(__name__)


# ── Provider feature matrix ─────────────────────────────────────────────


@dataclass(frozen=True)
class ProviderFeatures:
    """What a provider's API actually accepts, as far as we have proven.

    Values are ``unknown``/``None`` unless recorded in ``evidence``.
    """

    provider: str
    # "free" | "fixed" | "omit" | "unknown"
    temperature: str = "unknown"
    fixed_temperature: Optional[float] = None
    # "max_tokens" | "max_completion_tokens" | "unknown"
    max_tokens_field: str = "unknown"
    # "none" | "levels" | "always" | "effort" | "unknown"
    thinking: str = "unknown"
    tool_calls: Optional[bool] = None
    streaming_usage: Optional[bool] = None
    image_parts: Optional[bool] = None
    evidence: Mapping[str, str] = field(default_factory=dict)


def _features(provider: str, evidence: Mapping[str, str], **kwargs: Any) -> ProviderFeatures:
    """Build an entry, enforcing the grounding invariant at import time.

    Any field that claims a fact must have an evidence string; a claim
    without evidence is a bug in the table, not a fact.
    """
    defaults = {
        "temperature": "unknown",
        "max_tokens_field": "unknown",
        "thinking": "unknown",
        "tool_calls": None,
        "streaming_usage": None,
        "image_parts": None,
        "fixed_temperature": None,
    }
    for name, value in kwargs.items():
        if name not in defaults:
            raise ValueError(f"unknown feature field {name!r}")
        if value != defaults[name] and name not in evidence:
            raise ValueError(
                f"{provider}: feature {name}={value!r} recorded without evidence"
            )
    merged = {**defaults, **kwargs}
    return ProviderFeatures(provider=provider, evidence=dict(evidence), **merged)


# Recorded 2026-12-03..06 in this install. Evidence strings are checkable.
PROVIDER_MATRIX: Dict[str, ProviderFeatures] = {
    "subq": _features(
        "subq",
        evidence={
            "temperature": (
                "live 400 body (errors.log 2026-12-03, session 20261203_211601_bb1b): "
                "\"Unsupported value: 'temperature' must be 1.\" param=temperature code=unsupported_value"
            ),
            "fixed_temperature": "same recorded 400: the accepted value is exactly 1",
            "max_tokens_field": (
                "live calls sent max_tokens successfully (agent.log 2026-12-03, "
                "subq-savant-latest api calls #39/#40)"
            ),
            "thinking": (
                "docs.subq.ai/llms.txt: reasoning cannot be turned off; "
                "live 400 for reasoning_effort=none (\"Thinking cannot be disabled for this model.\")"
            ),
            "tool_calls": (
                "live tool call returned finish_reason=tool_calls (2026-12-03, "
                "calc tool, reasoning_tokens=28)"
            ),
            "streaming_usage": (
                "probe 2026-12-03: stream_options.include_usage=true returned a final "
                "usage chunk and data: [DONE]"
            ),
        },
        temperature="fixed",
        fixed_temperature=1,
        max_tokens_field="max_tokens",
        thinking="always",
        tool_calls=True,
        streaming_usage=True,
    ),
    "gemini": _features(
        "gemini",
        evidence={
            "temperature": (
                "live 400 body via vision_analyze (errors.log 2026-12-03): "
                "\"Unsupported value: 'temperature' must be 1.\""
            ),
            "fixed_temperature": "same recorded 400: the accepted value is exactly 1",
            "thinking": (
                "probe 2026-12-03 against gemini-4-hydrogen: thinkingLevel "
                "low/medium/high accepted, MINIMAL rejected with 400"
            ),
            "tool_calls": (
                "probe 2026-12-03: gemini-4-hydrogen returned a functionCall for the calc tool"
            ),
            "image_parts": "ai.google.dev Gemini docs: text, image, video, audio and PDF inputs",
        },
        temperature="fixed",
        fixed_temperature=1,
        thinking="levels",
        tool_calls=True,
        image_parts=True,
    ),
    "deepseek": _features(
        "deepseek",
        evidence={
            "temperature": "agent/transports/chat_completions.py: no fixed-temperature override for deepseek",
            "max_tokens_field": "run_agent.py::_max_tokens_param: no max_completion_tokens override for deepseek",
            "thinking": (
                "tests/run_agent/test_deepseek_reasoning_content_echo.py: reasoning_content "
                "must be echoed back on tool-call turns"
            ),
        },
        temperature="free",
        max_tokens_field="max_tokens",
        thinking="effort",
    ),
    "lmstudio": _features(
        "lmstudio",
        evidence={
            "temperature": "local OpenAI-compatible server; no override in the transport",
            "max_tokens_field": "local OpenAI-compatible server; no override in the transport",
            "thinking": "no reasoning fields in the local chat completions protocol",
        },
        temperature="free",
        max_tokens_field="max_tokens",
        thinking="none",
    ),
}

# Hostname → provider id, for endpoints that are not named providers.
PROVIDER_HOSTS: Dict[str, str] = {
    "api.subq.ai": "subq",
    "generativelanguage.googleapis.com": "gemini",
    "api.deepseek.com": "deepseek",
}


def _host_of(base_url: str) -> str:
    from urllib.parse import urlparse

    try:
        return (urlparse(str(base_url or "")).hostname or "").lower()
    except Exception:
        return ""


def provider_features(provider: str = "", base_url: str = "") -> Optional[ProviderFeatures]:
    """Resolve the matrix entry for a provider id or endpoint, if recorded."""
    name = (provider or "").strip().lower()
    if name.startswith("custom:"):
        name = name.split(":", 1)[1]
    if name in PROVIDER_MATRIX:
        return PROVIDER_MATRIX[name]
    host = _host_of(base_url)
    if host:
        for suffix, pid in PROVIDER_HOSTS.items():
            if host == suffix or host.endswith("." + suffix):
                return PROVIDER_MATRIX.get(pid)
    return None


# ── Structured error parsing ───────────────────────────────────────────


@dataclass(frozen=True)
class ProviderError:
    """Normalized error body from any provider shape."""

    status: Optional[int] = None
    type: str = ""
    code: str = ""
    param: str = ""
    message: str = ""

    def as_log_fields(self) -> str:
        return (
            f"status={self.status} type={self.type!r} code={self.code!r} "
            f"param={self.param!r}"
        )


def _status_from_exception(exc: Exception) -> Optional[int]:
    for attr in ("status_code",):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    if response is not None:
        value = getattr(response, "status_code", None)
        if isinstance(value, int):
            return value
    text = str(exc)
    m = re.search(r"\bHTTP\s+(\d{3})\b|\bError code:\s*(\d{3})\b", text)
    if m:
        return int(m.group(1) or m.group(2))
    return None


def _body_from_exception(exc: Exception) -> Dict[str, Any]:
    """Best-effort JSON body: attribute, response, then the printed dict."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        return body
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            parsed = response.json()
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    text = str(exc)
    # OpenAI SDK prints "Error code: 400 - {'error': {...}}" (Python repr).
    m = re.search(r"(\{.*\})\s*$", text, re.S)
    if m:
        chunk = m.group(1)
        for loader in (json.loads,):
            try:
                parsed = loader(chunk)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
        try:
            import ast

            parsed = ast.literal_eval(chunk)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


_PARAM_FROM_MESSAGE = (
    re.compile(r"unsupported value:\s*'([a-z0-9_]+)'", re.I),
    re.compile(r"unsupported parameter:\s*'?([a-z0-9_]+)'?", re.I),
    re.compile(r"unknown parameter:\s*'?([a-z0-9_]+)'?", re.I),
    re.compile(r"unrecognized (?:request )?argument:\s*'?([a-z0-9_]+)'?", re.I),
    re.compile(r"'([a-z0-9_]+)' is not supported", re.I),
)


def parse_provider_error(exc: Exception) -> ProviderError:
    """Extract status/type/code/param/message from any provider error shape.

    Handles the OpenAI-style ``{"error": {...}}`` envelope (SubQ, DeepSeek,
    OpenRouter, LM Studio), Anthropic's ``{"type": "error", "error": ...}``
    and Gemini's ``{"error": {"code": 400, "status": ...}}``.
    """
    body = _body_from_exception(exc)
    status = _status_from_exception(exc)
    err: Mapping[str, Any] = {}
    if isinstance(body.get("error"), dict):
        err = body["error"]
    elif body:
        err = body

    type_ = str(err.get("type") or "").strip()
    code = str(err.get("code") or "").strip()
    param = str(err.get("param") or "").strip()
    message = str(err.get("message") or "").strip()

    # Gemini: code is numeric, the meaningful code is "status".
    if code.isdigit():
        code = ""
    if not code and err.get("status"):
        code = str(err["status"]).strip()
    if not message:
        message = str(exc)[:500]
    if not param:
        for pattern in _PARAM_FROM_MESSAGE:
            m = pattern.search(message)
            if m:
                param = m.group(1)
                break
    return ProviderError(
        status=status,
        type=type_,
        code=code.lower(),
        param=param.lower(),
        message=message,
    )


# ── Retry-classification table ─────────────────────────────────────────


class ConformanceAction:
    STRIP_PARAM = "strip_param"          # retry the same call without `param`
    DISABLE_REASONING = "disable_reasoning"  # retry with reasoning params removed
    COMPRESS_CONTEXT = "compress_context"
    RETRY_BACKOFF = "retry_backoff"
    ROTATE_CREDENTIAL = "rotate_credential"
    FALLBACK_MODEL = "fallback_model"
    ABORT = "abort"


@dataclass(frozen=True)
class Decision:
    action: str
    param: str = ""
    basis: str = ""


# Keyed by (code, param) first, then code alone. Only entries with recorded
# evidence live here; everything else returns None and the caller keeps its
# previous behaviour.
ACTION_TABLE: Dict[tuple, Decision] = {
    ("unsupported_value", "temperature"): Decision(
        ConformanceAction.STRIP_PARAM,
        "temperature",
        "recorded 400 from SubQ/Gemini: temperature must be 1",
    ),
    ("unsupported_value", "reasoning_effort"): Decision(
        ConformanceAction.DISABLE_REASONING,
        "reasoning_effort",
        "recorded 400 from SubQ: thinking cannot be disabled",
    ),
    ("unsupported_parameter", ""): Decision(
        ConformanceAction.STRIP_PARAM,
        "",
        "generic unsupported_parameter code (existing behaviour, now via the code)",
    ),
    ("unknown_parameter", ""): Decision(
        ConformanceAction.STRIP_PARAM,
        "",
        "generic unknown_parameter code (existing behaviour, now via the code)",
    ),
    ("rate_limit_exceeded", ""): Decision(
        ConformanceAction.RETRY_BACKOFF,
        "",
        "recorded 429 from SubQ: input tokens per minute exceeded",
    ),
    ("model_not_found", ""): Decision(
        ConformanceAction.FALLBACK_MODEL,
        "",
        "standard OpenAI-compatible code for an unknown model id",
    ),
    ("context_length_exceeded", ""): Decision(
        ConformanceAction.COMPRESS_CONTEXT,
        "",
        "standard OpenAI-compatible code for an over-long request",
    ),
    ("invalid_api_key", ""): Decision(
        ConformanceAction.ROTATE_CREDENTIAL,
        "",
        "recorded 401 from OpenRouter: invalid API key",
    ),
}


# Status-keyed fallback for bodies that only carry an HTTP status (OpenRouter
# reports 401 as a numeric `code`). Only statuses with recorded evidence.
STATUS_TABLE: Dict[int, Decision] = {
    401: Decision(
        ConformanceAction.ROTATE_CREDENTIAL,
        "",
        "recorded 401 from OpenRouter: invalid API key",
    ),
    429: Decision(
        ConformanceAction.RETRY_BACKOFF,
        "",
        "recorded 429 from SubQ: input tokens per minute exceeded",
    ),
}


def conformance_action(
    exc: Exception,
    *,
    provider: str = "",
    base_url: str = "",
    log: bool = True,
) -> Optional[Decision]:
    """Return a structured recovery decision for *exc*, or None.

    None means "no conformance-backed decision" — the caller must keep its
    existing behaviour. A decision is logged with its basis so the logs alone
    explain a later retry/strip/abort.
    """
    err = parse_provider_error(exc)
    if err.status is None and not err.code and not err.param:
        return None

    decision = ACTION_TABLE.get((err.code, err.param))
    if decision is None:
        decision = ACTION_TABLE.get((err.code, ""))
    if decision is None and err.status is not None:
        decision = STATUS_TABLE.get(err.status)

    features = provider_features(provider, base_url)
    if decision is not None and decision.action == ConformanceAction.STRIP_PARAM:
        param = (decision.param or err.param).lower()
        if not param:
            decision = None
        else:
            basis = decision.basis
            if (
                param == "temperature"
                and features is not None
                and features.temperature == "fixed"
            ):
                # The provider fixes temperature: strip it rather than sending
                # a losing value. Evidence-backed (matrix entry).
                basis += f"; matrix: {features.provider} temperature={features.temperature}"
            decision = Decision(ConformanceAction.STRIP_PARAM, param, basis)

    if log:
        if decision is not None:
            logger.info(
                "provider-conformance: provider=%s %s action=%s param=%r basis=%s",
                (features.provider if features else provider) or "-",
                err.as_log_fields(),
                decision.action,
                decision.param,
                decision.basis,
            )
        else:
            logger.debug(
                "provider-conformance: provider=%s %s action=defer(outside table)",
                (features.provider if features else provider) or "-",
                err.as_log_fields(),
            )
    return decision
