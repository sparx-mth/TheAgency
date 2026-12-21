"""Headless action, evidence and ownership regressions for visual floor control."""
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from sparx_agency.core.planning.object_search.frontier_views.tests.rig import Plan
from sparx_agency.core.planning.object_search.interfaces import Detection
from sparx_agency.core.planning.object_search.tests.fixtures import FakeDetector, body_actions, frame, make_policy
from sparx_agency.core.planning.object_search.tests.visual_floor_rig import floor_scene, sample, visual_agent
from sparx_agency.core.planning.objnav.action_converter.transition import apply_action
from sparx_agency.core.planning.objnav.agent.headless_agent import HeadlessObjNavAgent
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError
from sparx_agency.core.planning.objnav.labels.datasets.gibson import gibson_label_mapper
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction as A
from sparx_agency.core.planning.objnav.types.pose import AgentPose


def test_original_headless_trace():
    """Pinned before enabling multi-floor observers, including converter idle turns."""
    p, ep = make_policy(FakeDetector("table"), actions=body_actions(True), warmed_up=False,
                        frontier_lifecycle={"mode": "anchor", "partition": "cognav_cc", "commitment": "rigid"})
    agent = HeadlessObjNavAgent(p, gibson_label_mapper())
    agent.reset(ep)
    trace = []
    for i in range(18):
        pose = AgentPose(.25 * max(i - 10, 0), 0, 0, math.radians(min(i, 10) * 30))
        trace.append(agent.act(frame(ep, i, depth=3., pose=pose)).action.name)
    assert trace == ["TURN_RIGHT" if i in (10, 16) else "TURN_LEFT" for i in range(18)]
    assert not p.frontiers.calls and not p._solver_records
    assert "visual_multifloor" not in p.configuration()["adaptation"]


@pytest.mark.parametrize("limit", [1, 2, 7])
def test_last_slot_has_no_service_or_target_claim_even_on_spawn(limit, monkeypatch):
    p, ep, agent = visual_agent(limit=limit)
    monkeypatch.setattr(p.building, "visual_spawn_pending", lambda obs: True)
    p.building.flights_seen_from_spawn = True
    for step in range(limit):
        obs = sample(ep, step, 0., yaw=.1 * step)
        result = agent.act(obs)
        command = p.plan(obs)
        assert p.plan(obs) is command
        p.notify_action(obs, result.action)
        assert (result.action == A.STOP) == (step == limit - 1)
    assert command.info["kind"] == "last_step_stop" and not command.info["target_confirmed"]
    assert p.stair_segmenter.calls == list(range(limit - 1)) and p.detector.calls == limit - 1
    assert p.visual_floors.budget.total == len(p.frame_log.records) == limit
    with pytest.raises(ObjNavInternalError):
        p.plan(sample(ep, limit, 0.))


def test_shadow_has_identical_motion_target_masks_model_inputs_and_orders(monkeypatch):
    class Detector:
        calls = 0

        def detect(self, rgb):
            self.calls += 1
            if self.calls <= 12:
                return []
            return [Detection("chair", .9, (50., 50., 51., 51.)), Detection("stairs", .8, (10., 10., 200., 140.))]

    def trace(mode):
        p, ep, agent = visual_agent(mode, 22, detector=Detector())
        p.building.storey_confirmed = True
        w = (Plan().free(-1, -2.5, 5, 2.5).wall(-1.1, -2.6, -1, 2.6).wall(-1, -2.6, 5, -2.5)
             .wall(-1, 2.5, 5, 2.6).wall(4.9, -2.5, 5, -1.8).wall(4.9, -.8, 5, .8).wall(4.9, 1.8, 5, 2.5)
             .free(5, -1.8, 5.8, -.8).free(5, .8, 5.8, 1.8).world())
        update = p.mapping.update
        questions = []
        def mapped(obs, **kwargs):
            update(obs, **kwargs)
            return w
        def answer(system, user, *, image_jpeg):
            questions.append((user, image_jpeg))
            return {"probability": .6}
        monkeypatch.setattr(p.mapping, "update", mapped)
        monkeypatch.setattr(p.vlm_client, "chat_json", answer)
        actions, masks = [], []
        for step in range(ep.max_steps):
            obs = sample(ep, step, .05 * max(0, step-10), yaw=math.radians(30 * min(10, step)), depth=.7)
            result = agent.act(obs)
            actions.append(result.action)
            masks.append([np.packbits(m).tobytes() for m in p.perception.masks.values()])
            if result.action == A.STOP:
                break
        if mode == "shadow":
            f = p.visual_floors
            assert f.diagnostics.reviews and all(r["shadow"] for r in f.diagnostics.reviews)
            assert len({r["step"] for r in f.diagnostics.reviews}) == len(f.diagnostics.reviews)
            json.dumps(f.diagnostics.reviews, allow_nan=False)
            assert f.budget.total == len(actions) and len(p.stair_segmenter.calls) == len(actions) - 1
            assert p.building.departure is None and p.building.switch is None and not p.building.allowed
        return actions, masks, questions, [r["order"] for r in p._solver_records]

    original = trace("off")
    assert original[2] and original[3] and any(original[1])
    assert original == trace("shadow")


@pytest.mark.parametrize("sign", [-1, 1])
def test_actual_headless_search_inspect_enter_land_and_search(monkeypatch, sign):
    p, ep, agent, capture = floor_scene(monkeypatch, sign)
    owner, pose = p.visual_floors, AgentPose(-1.5, 0., 0., math.pi / 3)
    phases, flight_actions = [], []
    for step in range(130):
        tx = owner.state.transaction
        p.detector.target = tx is not None
        obs = capture(step, pose)
        result = agent.act(obs)
        assert result.action != A.STOP and owner.budget.total == step + 1
        assert p.plan(obs) is p._decision_command
        phase = owner.state.phase
        if not phases or phases[-1] != phase:
            phases.append(phase)
        if tx is not None:
            assert not p.closing.active and not owner.last_frame.eligible
            flight_actions.append(result.action)
        if phase == "SEARCH" and owner.state.new_switches:
            break
        pose = apply_action(pose, result.action, ep.action_spec)
        if owner.state.transaction is not None:
            pose = replace(pose, z=sign * .18 * min(15, max(0, math.floor(pose.x / .25 + .5))))
    assert [state for state in phases if state not in ("PROVISIONAL", "VALIDATE_ENTRY")] == [
        "INSPECT", "SEARCH", "APPROACH_STAIRS", "TRAVERSE", "EXIT", "HANDOFF", "INITIALIZE", "SEARCH"]
    assert flight_actions.count(A.MOVE_FORWARD) >= 17 and not p.fallback.failures
    assert [a["status"] for a in owner.approaches] == ["inspected", "committed"]
    assert owner.approaches[0]["validation_actions"] <= 12
    assert len(owner.motion.records) == len(p.building.completed) == owner.state.new_switches == 1
    assert owner.state.closed == {0} and owner.state.active_floor == 1
    assert all(f.step > owner.motion.records[0].settled_step for f in owner.history.admissible(p.frame_log.records).values())
    assert not p.closing.bank.tracks
    assert not any(owner.history.permits_new(q) for q in owner.registry.on_floor(1) if q.direction == -sign)
    assert owner.budget.total == sum(owner.budget.owners.values())


def test_approach_preempted_without_a_failed_flight_or_lost_pursuit(monkeypatch):
    p, ep, agent, capture = floor_scene(monkeypatch, 1)
    owner, pose = p.visual_floors, AgentPose(-1.5, 0., 0., math.pi / 3)
    for step in range(90):
        p.detector.target = owner.state.phase == "APPROACH_STAIRS"
        obs = capture(step, pose)
        if p.detector.target:
            obs.depth_m[:] = 1.8
        result = agent.act(obs)
        if p.detector.target:
            break
        pose = apply_action(pose, result.action, ep.action_spec)
    assert owner.approaches[-1]["status"] == "local_target" and owner.approach is None
    assert owner.state.phase == "TARGET_CLOSING" and p.closing.budget.actions == 1
    assert not p.building.traversing and not owner.state.closed and not owner.motion.records
    assert all(not q.failures for q in owner.registry.on_floor(0))


def test_full_500_action_budget_never_requests_501(monkeypatch):
    from sparx_agency.core.planning.objnav.types.command import NavigationCommand
    p, ep, agent = visual_agent(limit=500)
    monkeypatch.setattr(p.building, "prepare_observation", lambda obs: None)
    monkeypatch.setattr(p.building, "visual_spawn_pending", lambda obs: True)
    monkeypatch.setattr(p.building, "visual_spawn_command", lambda obs: NavigationCommand.hold())
    actions = [agent.act(sample(ep, i, 0., yaw=(i % 12) * .5, depth=np.nan)).action for i in range(500)]
    assert actions[-1] == A.STOP and A.STOP not in actions[:-1]
    assert len(p.frame_log.records) == p.visual_floors.budget.total == 500
    assert p.closing.counts["last_step_stops"] == 1 and not p.closing.counts["stops"]
