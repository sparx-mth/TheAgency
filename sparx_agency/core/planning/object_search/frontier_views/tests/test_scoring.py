"""Tests for frontier VLM prompt selection and context-grounded scoring."""
from __future__ import annotations

import numpy as np
import pytest

from sparx_agency.core.planning.object_search.frontier_views.scoring import (
    CONTEXT_PROMPT_VERSION,
    PROMPT_VERSION,
    SYSTEM,
    SYSTEM_CONTEXT,
    ask_frontier,
    ask_frontier_details,
    frontier_probability,
)
from sparx_agency.core.planning.object_search.frontier_views.settings import LifecycleSettings


class _StubReasoner:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def chat_json(self, system, user, *, image_jpeg):
        self.calls.append((system, user, len(image_jpeg)))
        return self.reply


def test_context_prompt_requests_space_and_scales_integer_score():
    """boxed-frontier-context-v3 uses SYSTEM_CONTEXT and maps 0..100 integer scores to [0, 1]."""
    client = _StubReasoner({"space": "kitchen doorway", "cues": "counter and sink", "score": 78})
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    prob, details = ask_frontier_details(client, "sink", [rgb], prompt_version=CONTEXT_PROMPT_VERSION)
    assert prob == pytest.approx(0.78)
    assert details == {"space": "kitchen doorway", "cues": "counter and sink"}
    assert ask_frontier(client, "sink", [rgb], prompt_version=CONTEXT_PROMPT_VERSION) == pytest.approx(0.78)
    assert client.calls[0][0] == SYSTEM_CONTEXT
    assert "Target object: sink" in client.calls[0][1]


def test_default_prompt_keeps_legacy_v2_contract():
    """Omitting prompt_version preserves boxed-frontier-v2 behavior."""
    client = _StubReasoner({"probability": 0.42})
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    prob, details = ask_frontier_details(client, "chair", [rgb])
    assert prob == pytest.approx(0.42)
    assert details == {}
    assert ask_frontier(client, "chair", [rgb]) == pytest.approx(0.42)
    assert client.calls[0][0] == SYSTEM


@pytest.mark.parametrize("bad_reply", [
    {"space": "", "cues": "none", "score": 50},
    {"space": "hallway", "score": True},
    {"space": "hallway", "score": 101},
    {"space": "hallway", "score": -1},
    {"space": "hallway", "score": 0.5},
    {"probability": 0.5},
    "not a dict",
])
def test_context_parser_rejects_malformed_or_missing_fields(bad_reply):
    """Malformed context replies raise ValueError instead of falling back."""
    with pytest.raises(ValueError):
        frontier_probability(bad_reply, prompt_version=CONTEXT_PROMPT_VERSION)


def test_unknown_prompt_version_is_rejected_in_scoring_and_settings():
    """Both LifecycleSettings and ask_frontier reject unknown prompt versions."""
    assert LifecycleSettings().prompt_version == PROMPT_VERSION
    assert LifecycleSettings(prompt_version=CONTEXT_PROMPT_VERSION).prompt_version == CONTEXT_PROMPT_VERSION
    with pytest.raises(ValueError):
        LifecycleSettings(prompt_version="unknown-prompt")
    with pytest.raises(ValueError):
        ask_frontier(_StubReasoner({}), "bed", [np.zeros((32, 32, 3), dtype=np.uint8)], prompt_version="bad")
