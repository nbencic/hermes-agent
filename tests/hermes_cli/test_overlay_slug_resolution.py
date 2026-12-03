"""Test that overlay providers with mismatched models.dev keys resolve correctly.

HERMES_OVERLAYS keys may be models.dev IDs (e.g. "github-copilot") while
_PROVIDER_MODELS and config.yaml use Hermes IDs ("copilot").  The slug
resolution in list_authenticated_providers() Section 2 must bridge this gap.

Covers: #5223, #6492
"""

import os
from unittest.mock import patch


from hermes_cli.model_switch import list_authenticated_providers


# -- Copilot is hidden from the picker --------------------------------------

@patch.dict(os.environ, {"COPILOT_GITHUB_TOKEN": "fake-ghu"}, clear=False)
def test_copilot_hidden_from_picker():
    """Copilot stays out of the picker even when credentials are present."""
    providers = list_authenticated_providers(current_provider="copilot")

    slugs = {p["slug"] for p in providers}
    assert "copilot" not in slugs
    assert "copilot-acp" not in slugs
    assert "github-copilot" not in slugs, "models.dev slug must not leak in either"


# -- kimi-for-coding alias in auth.py ----------------------------------------

def test_kimi_for_coding_alias():
    """resolve_provider('kimi-for-coding') should return 'kimi-coding'."""
    from hermes_cli.auth import resolve_provider

    result = resolve_provider("kimi-for-coding")
    assert result == "kimi-coding"


# -- Generic slug mismatch providers -----------------------------------------

@patch.dict(os.environ, {"KIMI_API_KEY": "fake-key"}, clear=False)
def test_kimi_for_coding_overlay_uses_hermes_slug():
    """kimi-for-coding overlay should resolve to slug='kimi-coding'."""
    providers = list_authenticated_providers(current_provider="kimi-coding")

    kimi = next((p for p in providers if p["slug"] == "kimi-coding"), None)
    assert kimi is not None, "kimi-coding should appear when KIMI_API_KEY is set"
    assert kimi["is_current"] is True

    # Must NOT appear under the models.dev key
    kimi_mdev = next((p for p in providers if p["slug"] == "kimi-for-coding"), None)
    assert kimi_mdev is None, "kimi-for-coding slug should not appear (resolved to kimi-coding)"


@patch.dict(os.environ, {"KILOCODE_API_KEY": "fake-key"}, clear=False)
def test_kilo_overlay_uses_hermes_slug():
    """kilo overlay should resolve to slug='kilocode'."""
    providers = list_authenticated_providers(current_provider="kilocode")

    kilo = next((p for p in providers if p["slug"] == "kilocode"), None)
    assert kilo is not None, "kilocode should appear when KILOCODE_API_KEY is set"
    assert kilo["is_current"] is True

    kilo_mdev = next((p for p in providers if p["slug"] == "kilo"), None)
    assert kilo_mdev is None, "kilo slug should not appear (resolved to kilocode)"



def test_mapped_provider_credential_pool_visibility(monkeypatch):
    """Mapped providers should appear when credentials live only in auth-store credential_pool."""
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", lambda: {"google-ai-studio": {"env": ["GEMINI_API_KEY"]}})
    monkeypatch.setattr("agent.models_dev.PROVIDER_TO_MODELS_DEV", {"gemini": "google-ai-studio"})
    monkeypatch.setattr(
        "hermes_cli.auth._load_auth_store",
        lambda: {"providers": {}, "credential_pool": {"gemini": {"token": "fake"}}},
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    providers = list_authenticated_providers(current_provider="gemini")

    gemini = next((p for p in providers if p["slug"] == "gemini"), None)
    assert gemini is not None, "gemini should appear when auth-store credential_pool has creds"
    assert gemini["is_current"] is True
    assert gemini["total_models"] > 0
