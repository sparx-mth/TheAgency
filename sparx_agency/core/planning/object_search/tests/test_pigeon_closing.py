"""The PIGEON closing through the real policy, on synthetic frames with fake services.

A wall 2 m ahead with one box of the target on it, a segmenter that returns
the box as its mask, and a vision-language model that answers the
confirmation prompt as told. What is pinned: the legacy closing stays the
default; a detection alone never stops the episode; a confirmed object is
walked to and stopped at within PIGEON's stop distance; a refused one is
not; a frame no service answered for is not counted against the object; and
what the preset needs is refused loudly when missing.
"""
from __future__ import annotations

import math

import pytest

from sparx_agency.core.planning.object_search.closing.pigeon_closing import PigeonClosing
from sparx_agency.core.planning.object_search.closing.pigeon_settings import PigeonClosingSettings
from sparx_agency.core.planning.object_search.closing.pigeon_verifier import probe
from sparx_agency.core.planning.object_search.tests.fixtures import FakeDetector, make_policy
from sparx_agency.core.planning.object_search.tests.pigeon_fixtures import (
    RecheckDetector, ScopedDetector, Verdict, at, pigeon_policy)
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError


class _SmallWindow(Verdict):
    """A model server whose context window holds three camera frames and no more."""

    def chat_json(self, system, user, **kwargs):
        if len(kwargs.get("images_jpeg", ())) > 3:
            raise RuntimeError("request (4307 tokens) exceeds the available context size (4096 tokens)")
        return super().chat_json(system, user, **kwargs)


def test_the_verifiers_largest_request_is_probed_before_a_run_depends_on_it():
    llm = Verdict()
    assert probe(llm, PigeonClosingSettings()) == 6, "two maps and four views: the stagnation question"
    assert len(llm.ban_questions[0][1]["images_jpeg"]) == 6
    with pytest.raises(RuntimeError, match="exceeds the available context size.*LLM_NUM_CTX"):
        probe(_SmallWindow(), PigeonClosingSettings())
    assert probe(Verdict(), PigeonClosingSettings(stagnation_ban={"enabled": False})) == 4, "the final check's views"
    neither = PigeonClosingSettings(final_check={"enabled": False}, stagnation_ban={"enabled": False})
    assert probe(_SmallWindow(), neither) == 0, "with both rules off nothing is asked"


def test_the_legacy_closing_is_the_default_and_the_record_says_which_runs():
    legacy, _ = make_policy()
    assert type(legacy.closing).__name__ == "TargetClosing"
    assert legacy.configuration()["target_closing"]["method"] == "legacy"
    assert legacy.configuration()["target_closing"]["pigeon"] == {}
    pigeon, _ = pigeon_policy()
    assert isinstance(pigeon.closing, PigeonClosing)
    recorded = pigeon.configuration()["target_closing"]
    assert recorded["method"] == "pigeon" and recorded["pigeon"]["stop_distance_m"] == 0.90
    assert recorded["pigeon"]["fusion"]["reliable_threshold"] == 0.6, "every constant is in the run record"


def test_a_confirmed_object_is_walked_to_and_stopped_at_within_the_stop_distance():
    llm = Verdict("True")
    policy, ep = pigeon_policy(llm)
    first = policy.plan(at(ep, 0))
    closing = policy.closing
    assert len(llm.confirmations) == 1 and llm.candidates == 1, "one frame shown to the model, one candidate call"
    assert "Please do not confuse chair with the following objects: bench|couch|stool." in llm.confirmations[0][0]
    assert llm.confirmations[0][1]["max_tokens"] == 512 and llm.confirmations[0][1]["image_jpeg"]
    assert closing.active and closing.locked and closing.phase == "CLOSE"
    assert not first.stop and first.waypoints, "2 m away: a route, not a STOP"
    assert first.info["closing_method"] == "pigeon" and first.info["range_m"] > 0.9
    near = policy.plan(at(ep, 1, x=1.25))
    assert near.stop and near.info["kind"] == "target_stop"
    assert near.info["range_m"] <= 0.90 and closing.counts["stops"] == 1
    assert len(llm.final_checks) == 1, "the STOP at a reliable object passes the final check first"
    assert "candidate 3D region in 1 view(s)" in llm.final_checks[0][0] and "target object: chair" in llm.final_checks[0][0]
    assert len(llm.final_checks[0][1]["images_jpeg"]) == 1, "the frame taken 2 m away; the one at 0.78 m is too near"
    diag = closing.diagnostics()
    assert diag["final_check"]["counts"]["passed"] == 1 and diag["frames_kept"] == 2
    assert diag["locked"] and diag["started_step"] == 0 and diag["last_seen_step"] == 0 and len(diag["bbox"]) == 4


def test_a_detection_the_model_refuses_never_stops_the_episode():
    llm = Verdict("False")
    policy, ep = pigeon_policy(llm)
    for step in range(14):
        command = policy.plan(at(ep, step))
        assert not command.stop
    closing = policy.closing
    assert not closing.locked and closing.counts["stops"] == 0 and closing.counts["locks"] == 0
    assert 1 <= len(llm.confirmations) <= 5, "PIGEON's budget: at most five confirmations of one object"
    assert all(not row["confirmed"] for row in closing.diagnostics()["memory"]["objects"])


def test_a_weak_box_is_not_fused_and_a_failed_model_call_is_not_an_answer():
    weak, ep = pigeon_policy(Verdict("True"), RecheckDetector("chair", confidence=0.29))
    assert not weak.plan(at(ep, 0)).stop and not weak.closing.memory.objects, "under PIGEON's 0.30 score threshold"
    llm = Verdict(fail=RuntimeError("LLM request timed out"))
    policy, ep = pigeon_policy(llm)
    command = policy.plan(at(ep, 0))
    assert not command.stop and not policy.closing.locked
    assert policy.closing.verifier.failures == 1 and policy.closing.memory.objects[0].confirmation_count == 0
    with pytest.raises(ObjNavInternalError):
        drifted, ep = pigeon_policy(Verdict(fail=ObjNavInternalError("LLM model revision changed during evaluation")))
        drifted.plan(at(ep, 0))


class _Flaky(RecheckDetector):
    def __init__(self):
        super().__init__("chair")
        self.down = False

    def detect(self, rgb):
        if self.down:
            raise RuntimeError("detector timed out")
        return super().detect(rgb)


def test_a_frame_the_detector_did_not_answer_is_not_counted_against_the_object():
    detector = _Flaky()
    policy, ep = pigeon_policy(Verdict("True"), detector)
    policy.plan(at(ep, 0))
    before = policy.closing.memory.objects[0].labels["chair"].confidence
    detector.down = True
    policy.plan(at(ep, 1))
    assert policy.closing.counts["blind_frames"] == 1
    assert policy.closing.memory.objects[0].labels["chair"].confidence == before
    assert policy.closing.active, "the lock is kept across a frame without evidence"


def test_the_detector_is_asked_for_pigeons_class_name_and_the_setting_turns_that_off():
    detector = ScopedDetector("couch")
    policy, _ = pigeon_policy(detector=detector, category="sofa")
    # PIGEON's one class, and the stair prompts this method's own stair handling reads (upstream's `staircases`).
    asked = ("couch", "staircase", "stairs") if policy.building is not None else ("couch",)
    assert detector.prompts[-1] == asked and policy.closing.class_name == "couch"
    assert len(detector.prompts) == 2, "the policy's own prompt list first, then the preset's"
    assert policy.closing.diagnostics()["detector_prompts"] == list(asked)
    kept = ScopedDetector("sofa")
    policy, _ = pigeon_policy(detector=kept, category="sofa", pigeon={"paper_class_names": False})
    assert len(kept.prompts) == 1 and policy.closing.class_name == "sofa"


def test_what_the_preset_needs_is_refused_loudly_when_missing():
    with pytest.raises(ValueError, match="segmentation"):
        make_policy(target_closing={"method": "pigeon"})
    with pytest.raises(ValueError, match="no setting is silently ignored"):
        make_policy(target_closing={"pigeon": {"stop_distance_m": 0.5}})
    with pytest.raises(ValueError, match="method must be one of"):
        make_policy(target_closing={"method": "apexnav"})
    with pytest.raises(ValueError, match="recheck"):
        pigeon_policy(detector=FakeDetector("chair"))
    unchecked, _ = pigeon_policy(detector=FakeDetector("chair"), pigeon={"final_check": {"enabled": False}})
    assert unchecked.closing.check.settings.enabled is False, "without the final check any detector will do"


def test_pigeon_masking_is_independent_of_legacy_tracking_and_uses_the_frontier_client():
    p, ep = pigeon_policy(detector=RecheckDetector("chair", confidence=0.35), track_confidence=0.40)
    p.plan(at(ep, 0))
    assert p.perception.masks and p.closing.memory.objects
    assert p.closing.verifier.client is p.vlm_client


def test_invalid_candidate_setup_does_not_silently_remove_confusers():
    class Invalid(Verdict):
        def chat_json(self, system, user, **kwargs):
            return {"answer": []}

    p, ep = pigeon_policy(llm=Invalid())
    with pytest.raises(ObjNavInternalError, match="after 10 attempts"):
        p.plan(at(ep, 0))
    assert p.closing.verifier.candidate_calls == 10


def test_giving_a_goal_up_hands_the_action_back_with_one_turn_and_bans_the_place():
    policy, ep = pigeon_policy(Verdict("True"))
    obs = at(ep, 0)
    policy.plan(obs)
    closing = policy.closing
    assert closing.active
    goal = closing.goal_xy
    closing.walk.to_target = lambda *args, **kwargs: None          # no route and no free step toward the target
    released = closing.plan(obs, policy.last_world)
    assert released.info["kind"] == "target_released" and not released.stop and not closing.active
    assert math.isclose(abs(math.remainder(released.final_yaw - obs.pose.yaw, 2 * math.pi)),
                        ep.action_spec.turn_angle_rad)
    assert closing.bans.is_banned(goal) and closing.counts["goals_banned"] == 1
    assert "no route" in closing.last_release
    again = policy.plan(at(ep, 1))
    assert not closing.active and not again.stop, "the banned point is not taken again: the search has the action"
    assert again.info.get("kind") != "target_released"

