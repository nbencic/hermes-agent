"""Unit tests for the Gemini provider profile's output cap."""

from __future__ import annotations

import pytest


@pytest.fixture
def gemini_profile():
    """Resolve the registered Gemini profile through the real registry."""
    import model_tools  # noqa: F401
    import providers

    profile = providers.get_provider_profile("gemini")
    assert profile is not None
    return profile


def test_gemini4_gets_more_output_headroom(gemini_profile):
    # Reasoning shares the output budget; the catalog's 65536 leaves tool
    # calls truncated (finish_reason=length). The API accepts more.
    assert gemini_profile.get_max_tokens("gemini-4-hydrogen") == 131072
    assert gemini_profile.get_max_tokens("gemini-4-neon") == 131072


def test_other_gemini_models_keep_the_default(gemini_profile):
    assert gemini_profile.get_max_tokens("gemini-3.8-flash") is None
    assert gemini_profile.get_max_tokens("gemini-2.5-pro") is None


def test_code_assist_profile_does_not_raise_the_cap():
    import model_tools  # noqa: F401
    import providers

    profile = providers.get_provider_profile("google-gemini-cli")
    assert profile is not None
    assert profile.get_max_tokens("gemini-4-hydrogen") is None
