"""Tests for contrastive room-and-class VLM target verification."""
from __future__ import annotations

import numpy as np
import pytest

from sparx_agency.core.planning.object_search.perception.vlm_confirm import (
    OTHER_OPTION,
    SYSTEM_CONFIRM,
    VlmConfirmConfig,
    build_confirm_image,
    confirm_target,
    contrastive_options,
)


class _StubReasoner:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def chat_json(self, system, user, *, image_jpeg):
        self.calls.append((system, user, len(image_jpeg)))
        return self.reply


def test_contrastive_options_deduplicates_and_ends_with_other():
    """Target appears first, confusables are deduplicated, and 'other' closes the list."""
    opts = contrastive_options("tv_monitor")
    assert opts[0] == "tv_monitor"
    assert "picture" in opts
    assert opts[-1] == OTHER_OPTION
    custom = contrastive_options("bed", distractors=["Bed", "sofa", "other", "sofa", "table"])
    assert custom == ("bed", "sofa", "table", OTHER_OPTION)


def test_build_confirm_image_preserves_input_and_appends_crop_panel():
    """Panel composition never mutates input RGB and widens output when crop panel is enabled."""
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    panel = build_confirm_image(rgb, (20.0, 20.0, 80.0, 90.0), VlmConfirmConfig(include_crop_panel=True))
    single = build_confirm_image(rgb, (20.0, 20.0, 80.0, 90.0), VlmConfirmConfig(include_crop_panel=False))
    assert not rgb.any()
    assert panel.shape[0] == single.shape[0] == 120
    assert panel.shape[1] > single.shape[1]
    with pytest.raises(ValueError):
        build_confirm_image(rgb, (50.0, 50.0, 50.0, 80.0))


def test_confirm_target_accepts_only_target_at_or_above_threshold():
    """Confirmation requires both selecting the target over distractors and meeting min_confidence."""
    rgb = np.full((120, 160, 3), 128, dtype=np.uint8)
    box = (30.0, 30.0, 90.0, 90.0)
    ok_client = _StubReasoner({"room": "bedroom", "choice": "bed", "confidence": 82})
    verdict = confirm_target(ok_client, rgb, box, "bed")
    assert verdict.confirmed is True
    assert verdict.room == "bedroom"
    assert verdict.confidence == pytest.approx(0.82)
    assert ok_client.calls[0][0] == SYSTEM_CONFIRM

    low_conf = confirm_target(_StubReasoner({"room": "bedroom", "choice": "bed", "confidence": 45}), rgb, box, "bed")
    assert low_conf.confirmed is False

    distractor = confirm_target(_StubReasoner({"room": "kitchen", "choice": "counter", "confidence": 91}),
                                rgb, box, "bed")
    assert distractor.confirmed is False
    assert distractor.chosen == "counter"

    other = confirm_target(_StubReasoner({"room": "hallway", "choice": "other", "confidence": 95}), rgb, box, "bed")
    assert other.confirmed is False


@pytest.mark.parametrize("bad_reply", [
    {"room": "", "choice": "bed", "confidence": 80},
    {"room": "bedroom", "choice": "unicorn", "confidence": 80},
    {"room": "bedroom", "choice": "bed", "confidence": True},
    {"room": "bedroom", "choice": "bed", "confidence": 105},
    {"room": "bedroom", "choice": "bed", "confidence": 0.8},
    None,
])
def test_confirm_target_rejects_invalid_vlm_replies(bad_reply):
    """Out-of-option choices or invalid confidence values raise ValueError."""
    rgb = np.full((100, 100, 3), 64, dtype=np.uint8)
    with pytest.raises(ValueError):
        confirm_target(_StubReasoner(bad_reply), rgb, (10.0, 10.0, 60.0, 60.0), "bed")


def _fake_closing_fixture(vlm_client, *, vlm_confirm_stop=True, min_confidence=0.60, category="picture"):
    from types import SimpleNamespace
    from sparx_agency.core.planning.object_search.closing.target_closing import TargetClosing, TargetClosingSettings

    settings = TargetClosingSettings(
        vlm_confirm_stop=vlm_confirm_stop,
        vlm_confirm_min_confidence=min_confidence,
        stop_within_m=0.0,
    )
    policy = SimpleNamespace(
        settings=SimpleNamespace(target_closing=settings),
        vlm_client=vlm_client,
        target=SimpleNamespace(category=category),
        episode=SimpleNamespace(action_spec=SimpleNamespace(turn_angle_deg=30.0)),
        route_memory=SimpleNamespace(clear=lambda _why: None),
        _route=None,
        _goal=None,
        _target_xy=None,
        _target_id=None,
        _target_floor_id=None,
    )
    closing = TargetClosing(policy, target_only=True)
    closing.active = True
    closing.locked = True
    closing.xyz = (1.0, 0.0, 1.0)
    closing.anchor = (1.0, 0.0, 1.0)
    closing.floor_id = 0
    closing.box = (20.0, 20.0, 80.0, 80.0)
    obs = SimpleNamespace(
        rgb=np.full((120, 160, 3), 90, dtype=np.uint8),
        pose=SimpleNamespace(x=0.0, y=0.0, z=0.0, yaw=0.0),
        step=42,
    )
    return closing, obs


def test_target_closing_vlm_gate_accepts_confirmed_stop_and_vetoes_distractor():
    """TargetClosing._terminal confirms valid targets and releases + remembers VLM vetoes."""
    from sparx_agency.core.planning.object_search.closing.target_closing import TargetClosingSettings

    with pytest.raises(ValueError):
        TargetClosingSettings(vlm_confirm_stop="yes")
    with pytest.raises(ValueError):
        TargetClosingSettings(vlm_confirm_min_confidence=0.0)

    accept_closing, obs = _fake_closing_fixture(
        _StubReasoner({"room": "living room", "choice": "picture", "confidence": 85}))
    cmd_ok = accept_closing._terminal(obs, 0.8, 0.8, {"reason": "fresh sighting"})
    assert cmd_ok.stop is True
    assert accept_closing.vlm_confirm_accepts == 1
    assert accept_closing.vlm_confirm_vetoes == 0
    assert cmd_ok.info["vlm_confirm"]["confirmed"] is True

    veto_closing, obs2 = _fake_closing_fixture(
        _StubReasoner({"room": "hallway", "choice": "mirror", "confidence": 88}))
    cmd_veto = veto_closing._terminal(obs2, 0.8, 0.8, {"reason": "fresh sighting"})
    assert cmd_veto.stop is False
    assert veto_closing.phase == "RELEASED"
    assert veto_closing.vlm_confirm_vetoes == 1
    assert len(veto_closing.rejected) == 1
    assert "vlm_rejected:mirror(hallway)" in veto_closing.last_release

    no_vlm_closing, obs3 = _fake_closing_fixture(None)
    with pytest.raises(RuntimeError):
        no_vlm_closing._terminal(obs3, 0.8, 0.8, {"reason": "fresh sighting"})
