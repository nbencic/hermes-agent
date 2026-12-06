"""Encrypted reasoning is never shown verbatim.

SubQ streams its chain of thought encrypted (opaque ``rt1.*`` blobs). The
display keeps a live "Thinking…" indicator instead of dumping unreadable
tokens, while readable reasoning from other models passes through unchanged.
"""

from __future__ import annotations

from types import SimpleNamespace

from agent.agent_runtime_helpers import reasoning_is_opaque
from run_agent import AIAgent

SUBQ_BLOB = (
    "rt1.0.6TpMj3j8om/3EZQPDPpwtUofDV/2/Wn3IGkEb2RiwCx5uFJtjgK+XcqyD8WIGwGN3drTTzE"
    "/8cgrDu2Li70NTdRZNoF9nDSr5HWRKeI4vAy7l2gKjnm8ifEIF8HQGqEy43r2ZmncIo7pG/YMW/eFtQ=="
)


class TestOpaqueClassifier:
    def test_subq_rt1_blob_is_opaque(self):
        assert reasoning_is_opaque(SUBQ_BLOB)

    def test_long_base64_token_is_opaque(self):
        assert reasoning_is_opaque("A" * 80)

    def test_readable_prose_is_not_opaque(self):
        assert not reasoning_is_opaque(
            "The user wants a plan first, so I should lay out the phases before coding."
        )

    def test_short_or_empty_text_is_not_opaque(self):
        assert not reasoning_is_opaque("rt1")
        assert not reasoning_is_opaque("")
        assert not reasoning_is_opaque(None)  # type: ignore[arg-type]


class TestFireReasoningDelta:
    def _agent(self, seen):
        return SimpleNamespace(reasoning_callback=seen.append)

    def test_encrypted_blob_is_replaced_by_one_indicator(self):
        seen = []
        agent = self._agent(seen)
        AIAgent._fire_reasoning_delta(agent, SUBQ_BLOB)
        AIAgent._fire_reasoning_delta(agent, SUBQ_BLOB + "next-chunk")
        assert seen == ["Thinking…"]

    def test_plaintext_reasoning_passes_through(self):
        seen = []
        agent = self._agent(seen)
        AIAgent._fire_reasoning_delta(agent, "Considering the options…")
        assert seen == ["Considering the options…"]

    def test_indicator_resets_between_model_calls(self):
        seen = []
        agent = self._agent(seen)
        AIAgent._fire_reasoning_delta(agent, SUBQ_BLOB)
        AIAgent._reset_stream_delivery_tracking(agent)
        AIAgent._fire_reasoning_delta(agent, SUBQ_BLOB)
        assert seen == ["Thinking…", "Thinking…"]

    def test_no_callback_is_a_no_op(self):
        agent = SimpleNamespace(reasoning_callback=None)
        AIAgent._fire_reasoning_delta(agent, SUBQ_BLOB)  # must not raise
