"""Headless action, evidence and ownership regressions for visual floor control."""
import math

from sparx_agency.core.planning.object_search.tests.fixtures import FakeDetector, body_actions, frame, make_policy
from sparx_agency.core.planning.objnav.agent.headless_agent import HeadlessObjNavAgent
from sparx_agency.core.planning.objnav.labels.datasets.gibson import gibson_label_mapper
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
