"""Headless action, evidence and ownership regressions for visual floor control."""
import math

import pytest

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
