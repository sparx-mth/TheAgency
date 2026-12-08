"""The PIGEON closing's terminal rules through the real policy: the final check, the last resort, the last step.

The scene is ``pigeon_fixtures``' wall with one box of the target on it. A
"True" to the confirmation prompt makes the object reliable on the first
frame; what the model then answers to the final check decides the STOP.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

from sparx_agency.core.planning.object_search.tests.fixtures import FakeDetector, frame, make_policy
from sparx_agency.core.planning.object_search.tests.pigeon_fixtures import RecheckDetector, Verdict, at, pigeon_policy
from sparx_agency.core.planning.objnav.types.command import NavigationCommand

#: Where the agent stands within the stop distance of the wall (0.78 m from it).
NEAR = 1.25


def reliable(llm, **closing):
    """A policy whose first frame made the object on the wall a reliable target."""
    policy, ep = pigeon_policy(llm, **closing)
    assert not policy.plan(at(ep, 0)).stop and policy.closing.locked
    return policy, ep


def test_a_false_final_check_removes_the_object_and_hands_the_action_back_without_a_stop():
    llm = Verdict("True", final="False")
    policy, ep = reliable(llm)
    obs = at(ep, 1, x=NEAR)
    command = policy.plan(obs)
    closing = policy.closing
    assert not command.stop and command.info["kind"] == "target_released"
    assert math.isclose(abs(math.remainder(command.final_yaw - obs.pose.yaw, 2 * math.pi)),
                        ep.action_spec.turn_angle_rad), "one turn in place, as upstream's fallback"
    assert not closing.active and "final check" in closing.last_release and "false" in closing.last_release
    assert closing.memory.objects == [], "the one way an object is ever deleted"
    assert closing.counts["stops_vetoed"] == 1 and closing.counts["stops"] == 0
    assert closing.check.cooldown_until == 11 and closing.check.counts["removed"] == 1
    again = policy.plan(at(ep, 2, x=NEAR))
    assert not again.stop and not closing.active, "the search has the action; the box 0.78 m away is too near to fuse"


def test_an_answer_that_cannot_be_read_vetoes_once_and_the_next_arrival_stops_unchecked():
    llm = Verdict("True", final="Maybe")
    policy, ep = reliable(llm)
    first = policy.plan(at(ep, 1, x=NEAR))
    closing = policy.closing
    assert not first.stop and first.info["kind"] == "target_released" and len(closing.memory.objects) == 1
    assert closing.check.records[-1]["result"] == "invalid_response"
    second = policy.plan(at(ep, 2, x=NEAR))
    assert second.stop and second.info["kind"] == "target_stop", "within the cooldown an arrival passes unchecked"
    assert len(llm.final_checks) == 1 and closing.check.counts["cooldown_passes"] == 1


def test_the_same_views_are_not_shown_twice_for_one_object():
    llm = Verdict("True", final="Maybe")
    policy, ep = reliable(llm)
    policy.plan(at(ep, 1, x=NEAR))
    check, memory = policy.closing.check, policy.closing.memory
    check.cooldown_until = -1                              # the cooldown is over
    assert not check.allows_stop(2, memory, memory.objects[0].id)
    assert check.records[-1]["result"] == "same_views_already_checked" and len(llm.final_checks) == 1
    assert not check.allows_stop(30, memory, 99) and check.records[-1]["result"] == "missing_target_cloud"


def test_an_unconfirmed_final_check_lets_the_stop_through_and_the_setting_turns_the_check_off():
    llm = Verdict("True", final="Unconfirmed")
    policy, ep = reliable(llm)
    assert policy.plan(at(ep, 1, x=NEAR)).stop and len(llm.final_checks) == 1
    unchecked = Verdict("True", final="False")
    policy, ep = reliable(unchecked, pigeon={"final_check": {"enabled": False}})
    assert policy.plan(at(ep, 1, x=NEAR)).stop and unchecked.final_checks == []
    assert policy.closing.detector_prompts is None and policy.detector.rechecks == []


def test_the_last_allowed_action_is_a_stop():
    policy, ep = pigeon_policy(Verdict("False"), max_steps=4)
    commands = [policy.plan(at(ep, step)) for step in range(4)]
    assert [command.stop for command in commands] == [False, False, False, True]
    assert commands[-1].info["kind"] == "last_step_stop" and policy.closing.counts["last_step_stops"] == 1
    policy, ep = pigeon_policy(Verdict("False"), max_steps=4, pigeon={"stop_on_last_step": False})
    assert not any(policy.plan(at(ep, step)).stop for step in range(4))


def test_last_stop_overrides_pending_spawn_recovery(monkeypatch):
    p, ep = pigeon_policy(max_steps=2)
    monkeypatch.setattr(p, "_spawn_priority", lambda obs: True)
    assert p.plan(at(ep, 1)).info["kind"] == "last_step_stop"


def test_historical_recheck_allows_stop_without_any_accepted_terminal_box(monkeypatch):
    model = Verdict()
    p, ep = reliable(model)
    monkeypatch.setattr(p.detector, "detect", lambda rgb: [])
    command = p.plan(at(ep, 1, x=NEAR))
    assert not p.perception.detections and command.stop and command.info["kind"] == "target_stop"
    assert not command.info["target_visible"] and model.final_checks


def test_geometric_stagnation_preempts_a_simultaneous_near_stop(monkeypatch):
    model = Verdict()
    p, ep = reliable(model)
    monkeypatch.setattr(p.closing.progress, "stagnant", lambda *args: True)
    command = p.plan(at(ep, 1, x=NEAR))
    assert not command.stop and not p.closing.active and not model.final_checks
    assert p.closing.counts["goals_banned"] == 1


def unconfirmed_suspect(llm, detector=None, **closing):
    """A policy that has had five answers about the box on the wall and none a yes.

    The search is held in its opening look-around, during which no
    viewpoint is taken: the object is only ever looked at from the origin.
    """
    policy, ep = pigeon_policy(llm, detector, **closing)
    policy.warmup_actions = 0
    for step in range(13):
        assert not policy.plan(at(ep, step)).stop
    assert policy.closing.memory.objects[0].confirmation_count == 5
    assert not policy.closing.memory.reliable and not policy.closing.active
    return policy, ep


def test_with_nothing_left_to_explore_the_best_unreliable_object_is_walked_to_and_stopped_at_unchecked():
    llm = Verdict("Unconfirmed")
    policy, ep = unconfirmed_suspect(llm)        # suspected at 0.9, never reliable
    closing = policy.closing
    resort = closing.exploration_exhausted(at(ep, 12), policy.last_world)
    assert resort is not None and not resort.stop and resort.info["last_resort"] is True
    assert closing.active and closing.last_resort and not closing.checked and closing.counts["last_resorts"] == 1
    arrived = policy.plan(at(ep, 13, x=NEAR))
    assert arrived.stop and arrived.info["kind"] == "target_stop" and llm.final_checks == [], "no final check"
    weak, ep = unconfirmed_suspect(Verdict("Unconfirmed"), RecheckDetector("chair", confidence=0.45))
    assert weak.closing.exploration_exhausted(at(ep, 12), weak.last_world) is None, "0.45 is not above 0.5"
    off, ep = unconfirmed_suspect(Verdict("Unconfirmed"), pigeon={"no_frontier_fallback": False})
    assert off.closing.exploration_exhausted(at(ep, 12), off.last_world) is None


def exhausted(policy):
    """Leave the search with nothing to explore: no frontier to walk to, and a fallback that can only hold."""
    policy.warmup_actions = policy.settings.warmup_steps              # the look-around is over: the search decides
    policy.frontiers.plan = lambda obs, world: None
    policy.fallback.plan = lambda obs, world, reason=None: NavigationCommand.hold(info={"kind": "fallback_hold"})


def test_new_accessible_frontier_ends_unreliable_last_resort():
    p, ep = unconfirmed_suspect(Verdict("Unconfirmed"))
    c = p.closing
    assert c.exploration_exhausted(at(ep, 12), p.last_world) and c.active
    p.frontiers.nodes[99999] = SimpleNamespace(node_id=99999, xy=(5, 5))
    p.frontiers.ledger.observe(13, p.frontiers.nodes)
    c.observe(at(ep, 13))
    assert not c.active and c.last_release == "a new frontier is available"


def test_the_search_offers_the_closing_its_last_resort_before_it_stops_for_want_of_frontiers():
    policy, ep = unconfirmed_suspect(Verdict("Unconfirmed"))
    exhausted(policy)
    command = policy.plan(at(ep, 13))
    assert not command.stop and command.info["last_resort"] is True and command.info["phase"] == "target_close"
    assert policy.closing.active and policy.closing.counts["last_resorts"] == 1
    weak, ep = unconfirmed_suspect(Verdict("Unconfirmed"), RecheckDetector("chair", confidence=0.45))
    exhausted(weak)
    stopped = weak.plan(at(ep, 13))
    assert stopped.stop and stopped.info["kind"] == "exploration_exhausted", "no candidate: the search's own STOP stands"
    assert not weak.closing.active and weak.closing.counts["last_resorts"] == 0


def test_every_detector_box_reaches_the_memory_without_the_alias_deduplication():
    policy, ep = pigeon_policy(Verdict("True"), RecheckDetector("chair", duplicate=True))
    policy.plan(at(ep, 0))
    assert len(policy.perception.detections) == 2 and policy._duplicates_removed == 0
    assert [row["status"] for row in policy.closing.memory.records] == ["created", "merged"]
    legacy, ep = make_policy(FakeDetector(duplicate=True))
    legacy.plan(frame(ep, 0))
    assert len(legacy.perception.detections) == 1 and legacy._duplicates_removed == 1, "the legacy closing is unchanged"
