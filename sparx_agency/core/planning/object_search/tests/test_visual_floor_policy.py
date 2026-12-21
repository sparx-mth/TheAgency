"""Headless action, evidence and ownership regressions for visual floor control."""
import math
import json

import numpy as np
import pytest

from sparx_agency.core.planning.object_search.frontier_views.tests.rig import Plan
from sparx_agency.core.planning.object_search.interfaces import Detection
from sparx_agency.core.planning.object_search.tests.fixtures import FakeDetector, body_actions, frame, make_policy
from sparx_agency.core.planning.object_search.tests.visual_floor_rig import sample, visual_agent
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
