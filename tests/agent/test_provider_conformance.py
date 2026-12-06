"""Provider conformance matrix + structured error taxonomy.

Fixtures below are the recorded error bodies from this install's logs
(errors.log / desktop.log, 2026-12-03..06) reproduced in the exact string
shape the OpenAI SDK raises. They are data, not assumptions: the classifier
must reach the same decision for the same recorded body.
"""

from __future__ import annotations

import pytest

from agent.provider_conformance import (
    ACTION_TABLE,
    ConformanceAction,
    PROVIDER_MATRIX,
    _features,
    conformance_action,
    parse_provider_error,
    provider_features,
)


class FakeAPIError(Exception):
    """Mimics openai.APIStatusError: message text, status_code, body."""

    def __init__(self, text: str, status_code: int | None = None, body: dict | None = None):
        super().__init__(text)
        if status_code is not None:
            self.status_code = status_code
        if body is not None:
            self.body = body


# ── Recorded fixtures ──────────────────────────────────────────────────

SUBQ_TEMPERATURE = FakeAPIError(
    "Error code: 400 - {'error': {'message': \"Unsupported value: 'temperature' must be 1.\", "
    "'type': 'invalid_request_error', 'code': 'unsupported_value', 'param': 'temperature'}}",
    status_code=400,
)

SUBQ_REASONING_OFF = FakeAPIError(
    "Error code: 400 - {'error': {'message': 'Thinking cannot be disabled for this model.', "
    "'type': 'invalid_request_error', 'code': 'unsupported_value', 'param': 'reasoning_effort'}}",
    status_code=400,
)

SUBQ_RATE_LIMIT = FakeAPIError(
    "Error code: 429 - {'error': {'message': \"Input tokens per minute limit exceeded for model "
    "'subq-savant-1.4'\", 'type': 'rate_limit_error', 'code': 'rate_limit_exceeded'}}",
    status_code=429,
)

OPENROUTER_BAD_KEY = FakeAPIError(
    "Error code: 401 - {'error': {'message': 'Invalid API key: this is not an OpenRouter API key. "
    'OpenRouter keys start with "sk-or-".\', \'code\': 401}}',
    status_code=401,
)

LMSTUDIO_NO_MODEL = FakeAPIError(
    "Error code: 400 - {'error': {'message': 'No models loaded. Please load a model in the "
    "developer page or use the \\'lms load\\' command.', 'type': 'invalid_request_error', "
    "'param': 'model', 'code': None}}",
    status_code=400,
)

GEMINI_MINIMAL = {
    "error": {
        "code": 400,
        "message": "Thinking level MINIMAL is not supported for this model. Please retry with other thinking level.",
        "status": "INVALID_ARGUMENT",
    }
}

MAXTOK_400 = (
    "Error code: 400 - {'error': {'message': \"Unsupported parameter: 'max_tokens' is not "
    "supported with this model. Use 'max_completion_tokens' instead.\", 'type': "
    "'invalid_request_error', 'param': 'max_tokens', 'code': 'unsupported_parameter'}}"
)



# ── Matrix grounding ──────────────────────────────────────────────────


class TestMatrix:
    def test_every_recorded_fact_has_evidence(self):
        for provider, features in PROVIDER_MATRIX.items():
            for name, value in (
                ("temperature", features.temperature),
                ("max_tokens_field", features.max_tokens_field),
                ("thinking", features.thinking),
                ("tool_calls", features.tool_calls),
                ("streaming_usage", features.streaming_usage),
                ("image_parts", features.image_parts),
            ):
                known = value not in ("unknown", None)
                assert not known or name in features.evidence, (
                    f"{provider}.{name}={value!r} has no evidence"
                )

    def test_claim_without_evidence_is_rejected(self):
        with pytest.raises(ValueError):
            _features("bogus", evidence={}, temperature="fixed")

    def test_evidence_without_claim_is_allowed(self):
        entry = _features("bogus", evidence={"temperature": "docs"}, temperature="unknown")
        assert entry.temperature == "unknown"

    def test_lookup_by_provider_id_and_host(self):
        assert provider_features("subq").provider == "subq"
        assert provider_features("custom:subq").provider == "subq"
        assert provider_features(base_url="https://api.subq.ai/v1").provider == "subq"
        assert provider_features(base_url="https://generativelanguage.googleapis.com/v1beta").provider == "gemini"
        assert provider_features("nonexistent-provider") is None


# ── Structured parsing ───────────────────────────────────────────────


class TestParseProviderError:
    def test_openai_envelope(self):
        err = parse_provider_error(SUBQ_TEMPERATURE)
        assert err.status == 400
        assert err.code == "unsupported_value"
        assert err.param == "temperature"
        assert err.type == "invalid_request_error"

    def test_param_inferred_from_message_when_absent(self):
        exc = FakeAPIError(MAXTOK_400, status_code=400)
        err = parse_provider_error(exc)
        assert err.code == "unsupported_parameter"
        assert err.param == "max_tokens"

    def test_gemini_shape(self):
        exc = FakeAPIError(str(GEMINI_MINIMAL), status_code=400, body=GEMINI_MINIMAL)
        err = parse_provider_error(exc)
        assert err.status == 400
        assert err.message.startswith("Thinking level MINIMAL")

    def test_numeric_code_is_not_treated_as_a_code(self):
        err = parse_provider_error(OPENROUTER_BAD_KEY)
        assert err.code == ""
        assert err.status == 401


# ── Decision table ───────────────────────────────────────────────────


class TestConformanceAction:
    def test_temperature_rejection_strips_temperature(self):
        decision = conformance_action(SUBQ_TEMPERATURE, provider="subq")
        assert decision.action == ConformanceAction.STRIP_PARAM
        assert decision.param == "temperature"
        assert "temperature" in decision.basis

    def test_reasoning_off_disables_reasoning(self):
        decision = conformance_action(SUBQ_REASONING_OFF, provider="subq")
        assert decision.action == ConformanceAction.DISABLE_REASONING

    def test_generic_unsupported_parameter_strips_named_param(self):
        exc = FakeAPIError(MAXTOK_400, status_code=400)
        decision = conformance_action(exc)
        assert decision.action == ConformanceAction.STRIP_PARAM
        assert decision.param == "max_tokens"

    def test_rate_limit_maps_to_backoff(self):
        assert conformance_action(SUBQ_RATE_LIMIT).action == ConformanceAction.RETRY_BACKOFF

    def test_bad_key_maps_to_rotation(self):
        assert conformance_action(OPENROUTER_BAD_KEY).action == ConformanceAction.ROTATE_CREDENTIAL

    def test_lmstudio_no_model_has_no_conformance_decision(self):
        # param=model with code=None: no recorded action, defer to the caller.
        assert conformance_action(LMSTUDIO_NO_MODEL) is None

    def test_unknown_shape_defers(self):
        assert conformance_action(FakeAPIError("connection reset by peer")) is None

    def test_table_entries_carry_a_basis(self):
        for key, decision in ACTION_TABLE.items():
            assert decision.basis, f"action table entry {key} has no basis"


# ── Integration with the existing retry surfaces ─────────────────────


class TestIntegration:
    def test_aux_matcher_recognises_subq_temperature(self):
        from agent.auxiliary_client import _is_unsupported_parameter_error

        # Recorded 400 from SubQ/Gemini; the substring matcher missed it.
        assert _is_unsupported_parameter_error(SUBQ_TEMPERATURE, "temperature") is True

    def test_aux_matcher_keeps_legacy_behaviour(self):
        from agent.auxiliary_client import _is_unsupported_parameter_error

        assert _is_unsupported_parameter_error(
            FakeAPIError(MAXTOK_400, status_code=400), "max_tokens"
        ) is True
        assert _is_unsupported_parameter_error(
            FakeAPIError("some unrelated failure", status_code=500), "temperature"
        ) is False

    def test_classifier_routes_temperature_rejection_to_format_error(self):
        from agent.error_classifier import FailoverReason, classify_api_error

        result = classify_api_error(SUBQ_TEMPERATURE, provider="subq")
        assert result.reason == FailoverReason.format_error
        assert result.retryable is False
        assert result.should_fallback is False
        assert result.error_context.get("param") == "temperature"

    def test_classifier_still_handles_rate_limit_by_status(self):
        from agent.error_classifier import classify_api_error

        result = classify_api_error(SUBQ_RATE_LIMIT, provider="subq")
        assert result.status_code == 429
        assert result.retryable is True
