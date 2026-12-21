"""Full and lean visual evidence, replay and offline paired denominators."""
import json

import pytest

from sparx_agency.core.planning.object_search.frontier_views.settings import LifecycleSettings
from sparx_agency.core.planning.object_search.tests.test_visual_floor_transaction import enter
from sparx_agency.core.planning.object_search.tests.visual_floor_rig import sample, visual_agent
from sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_view_replay import replay
from sparx_agency.tasks.planning.objnav_benchmark_runtime.progress import lean_episode_info
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_frontier_view_replay import write_run
from sparx_agency.tasks.planning.objnav_benchmark_runtime.visualization import method_snapshot


def test_step_and_lean_keep_only_their_evidence():
    p, ep, agent = visual_agent(limit=3)
    for step in range(3):
        action = agent.act(sample(ep, step, 0.))
        row = method_snapshot(p)["visual_multifloor"]
        assert row["step"] == step == row["frame"]["step"] and row["R"] == 3 - step
        assert row["emitted"] == action.action.name and row["episode_actions"] == step + 1
        json.dumps(row, allow_nan=False)
    info = agent.episode_info()
    data = info["policy"]["visual_multifloor"]
    assert data["summary"]["stop_reason"] == "last_step_stop"
    assert len(data["frames"]) == sum(data["summary"]["owner_actions"].values()) == 3
    lean = lean_episode_info(info)["policy"]["visual_multifloor"]
    assert set(lean) == {"schema", "shadow", "summary"} and lean["summary"] == data["summary"]
    json.dumps(info, allow_nan=False)
    p, ep, agent = visual_agent("off", 1)
    agent.act(sample(ep, 0, 0.))
    assert "visual_multifloor" not in method_snapshot(p) and "visual_multifloor" not in agent.episode_info()["policy"]


@pytest.mark.parametrize("retreat", [False, True])
def test_only_real_settlement_reports_a_destination(monkeypatch, retreat):
    p, ep, agent = enter(monkeypatch, 1)
    if retreat:
        p.building.transition.failures = 4
    for i in range(1, 20):
        x, z = (-.25 * i, 0.) if retreat else (.25 * i, min(i, 15) * .18)
        agent.act(sample(ep, i + 6, x, z))
        if not p.building.traversing:
            break
        step = method_snapshot(p)["visual_multifloor"]
        assert step["inventory_step"] == 6 and not step["frame"]["eligible"]
        assert step["inventory_shape"] == [240, 240] and step["inventory_floor"] == 0
    info = agent.episode_info()["policy"]
    data = info["visual_multifloor"]
    tx, = data["transitions"]
    assert tx["status"] == ("retreated" if retreat else "arrived")
    assert (tx["destination_id"] is None) == retreat
    assert data["summary"]["verified_retreats"] == int(retreat)
    assert data["summary"]["up_arrivals"] == len(info["building"]["completed_transitions"]) == int(not retreat)
    json.dumps(info, allow_nan=False)


def test_interrupted_spawn_is_not_an_arrival(monkeypatch):
    p, ep, agent = visual_agent(limit=3, multifloor={"spawn_leave_after_actions": 1})
    t = p.building.terrain
    p.mapping.atlas.plateau_observer = t.plateau_area = lambda pose: 1.
    monkeypatch.setattr(t, "_candidate_paths", lambda pose: setattr(t, "candidates", [
        dict(direction=1, rise_m=.54, path=[(0., 0., 0.), (.75, 0., .54)])]))
    for step in range(3):
        agent.act(sample(ep, step, 0.))
    data = agent.episode_info()["policy"]["visual_multifloor"]
    tx, = data["transitions"]
    assert tx["status"] == "unfinished" and tx["interrupted_by_budget"] and tx["destination_id"] is None
    assert data["summary"]["budget_exhaustion_phase"] == "TRAVERSE"


def test_tagged_replay_excludes_provisional_transit_and_prior_visits(tmp_path):
    recording, frames = write_run(tmp_path)
    path = recording / "steps.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        step = row["step"]
        kind = {0: "provisional", 3: "flight", 4: "retreat", 5: "handoff"}.get(step, "stable")
        epoch = 1 + int(step >= 6)
        row["method"]["visual_multifloor"] = dict(
            epoch=epoch, inventory_step=step, inventory_floor=0,
            frame=dict(kind=kind, eligible=kind == "stable", floor_id=0, epoch=epoch, step=step))
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = replay(recording, frames, lifecycle=LifecycleSettings(mode="three_view"))
    assert not {0, 3, 4, 5}.intersection(result.capture_visits)
    assert all(not result.steps[i]["nodes"] for i in (0, 3, 4, 5))
    assert result.events["selected"]
    for event in result.events["selected"]:
        assert all(result.capture_visits[v.step] == result.capture_visits[event.step] for v in event.views.views)
