"""The custom-endpoint context probe is negatively cached per base URL.

The desktop backend hosts many sessions in one process; every agent init used
to re-pay the probe timeouts against an endpoint that is simply down. The
negative result is now kept for _PROBE_DOWN_TTL_SECONDS and cleared as soon
as any probe succeeds.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from agent import model_metadata as mm

URL = "http://127.0.0.1:59999/v1"
MODEL = "totally-unknown-model-xyz"


@pytest.fixture(autouse=True)
def _clean_state():
    mm._probe_down_at.clear()
    yield
    mm._probe_down_at.clear()


def _resolve(monkeypatch):
    return mm.get_model_context_length(MODEL, URL)


def test_failed_probe_is_not_retried_within_ttl():
    with patch.object(mm, "_resolve_endpoint_context_length", return_value=None) as probe, \
         patch.object(mm, "_query_ollama_api_show", return_value=None) as ollama, \
         patch.object(mm, "_query_local_context_length", return_value=None) as local:
        _resolve(None)
        _resolve(None)
        _resolve(None)

    assert probe.call_count == 1, "endpoint probes must run once per TTL, not per call"
    assert ollama.call_count == 1
    assert local.call_count <= 1
    assert URL.rstrip("/") in mm._probe_down_at


def test_probe_runs_again_after_ttl_expiry():
    with patch.object(mm, "_resolve_endpoint_context_length", return_value=None) as probe, \
         patch.object(mm, "_query_ollama_api_show", return_value=None), \
         patch.object(mm, "_query_local_context_length", return_value=None):
        _resolve(None)
        assert probe.call_count == 1
        # Age the entry past the TTL instead of sleeping.
        mm._probe_down_at[URL.rstrip("/")] -= mm._PROBE_DOWN_TTL_SECONDS + 1
        _resolve(None)

    assert probe.call_count == 2


def test_successful_probe_clears_negative_cache():
    with patch.object(mm, "_resolve_endpoint_context_length", return_value=None), \
         patch.object(mm, "_query_ollama_api_show", return_value=None), \
         patch.object(mm, "_query_local_context_length", return_value=None):
        _resolve(None)
    assert URL.rstrip("/") in mm._probe_down_at

    with patch.object(mm, "_resolve_endpoint_context_length", return_value=123456), \
         patch.object(mm, "_query_ollama_api_show", return_value=None), \
         patch.object(mm, "_query_local_context_length", return_value=None):
        mm._probe_down_at.clear()  # simulate TTL expiry, then a healthy probe
        assert _resolve(None) == 123456

    assert URL.rstrip("/") not in mm._probe_down_at
