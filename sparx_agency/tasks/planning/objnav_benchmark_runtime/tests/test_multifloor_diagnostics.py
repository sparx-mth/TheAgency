"""Full and lean visual evidence, replay and offline paired denominators."""
import json
from dataclasses import replace

import pytest

from sparx_agency.core.planning.object_search.frontier_views.settings import LifecycleSettings
from sparx_agency.core.planning.object_search.tests.test_visual_floor_transaction import enter
from sparx_agency.core.planning.object_search.tests.visual_floor_rig import sample, visual_agent
from sparx_agency.tasks.planning.objnav_benchmark.aggregate import summarise
from sparx_agency.tasks.planning.objnav_benchmark.logger import MetricsLogger
from sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_view_replay import replay
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import multifloor_report as report
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import MP3D_V1
from sparx_agency.tasks.planning.objnav_benchmark_runtime.progress import lean_episode_info
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_frontier_view_replay import write_run
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_mp3d import SCENE, row, write_release
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_mp3d_evaluation import record, run_config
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
    for item in rows:
        step = item["step"]
        kind = {0: "provisional", 3: "flight", 4: "retreat", 5: "handoff"}.get(step, "stable")
        epoch = 1 + int(step >= 6)
        item["method"]["visual_multifloor"] = dict(
            epoch=epoch, inventory_step=step, inventory_floor=0,
            frame=dict(kind=kind, eligible=kind == "stable", floor_id=0, epoch=epoch, step=step))
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = replay(recording, frames, lifecycle=LifecycleSettings(mode="three_view"))
    assert not {0, 3, 4, 5}.intersection(result.capture_visits)
    assert all(not result.steps[i]["nodes"] for i in (0, 3, 4, 5))
    assert result.events["selected"]
    for event in result.events["selected"]:
        assert all(result.capture_visits[v.step] == result.capture_visits[event.step] for v in event.views.views)


def write_comparison(directory, release, mode, *, count=3, seed=17):
    ids = list(release.episode_ids())[:count]
    cfg = run_config(release, method="rpt", selected=ids)
    policy, _, _ = visual_agent(mode)
    method = policy.configuration()
    method["method"] = "rpt"
    services = dict(detector={"metadata": {"backend": "ascent"}}, segmenter={"model": "mobile_sam.pt"},
                    vlm={"digest": "vlm"})
    if mode != "off":
        method["visual_multifloor"]["services"] = dict(
            services, prior_assets={}, stair_threshold=.6,
            rednet={"metadata": {"receipt": {"sha256": "pin"}, "stair_class_id": 17,
                                 "preprocessing": "rednet-rgbd-v1", "scene": None}})
    cfg.update(seed=seed, source_sha256="source", agent_converter={}, evaluation={}, kinematics={}, renderer="test",
               policy=method, method=dict(method, detector=services["detector"], segmenter=services["segmenter"],
                                          llm_identity=services["vlm"], llm={"seed": seed}),
               dataset=release.manifest(hash_scenes=True), lean_records=False, recording=dict(enabled=True, video=False))
    rows = []
    for index, key in enumerate(ids):
        error = "agent failed" if index == 2 and mode == "active" else None
        success = index == (1 if mode == "active" else 0)
        score = record(key, error=error, distance=.05 if success else 3.)
        if mode == "active" and not error:
            transitions = []
            if index == 1:
                phases = dict(approach_actions=3, align=2, validation=2, flight=15, exit=4, orientation=5)
                transitions.append(dict(kind="new", direction=-1, commit_step=7, settled_step=24, status="arrived",
                                        destination_id=1, retreat_step=None, reason="exit_verified", actual=phases,
                                        quote=dict(phases, expected_actions=28, upper_actions=30), actual_actions=31,
                                        remaining_on_landing=475, next_visit=dict(search_actions=10, gain20_m2=None,
                                                                                  gain60_m2=None, first_target_step=35)))
            visual = dict(schema=report.VERSION, shadow=False, summary=dict(episode_actions=score.steps, stop_reason="target_stop"),
                          portals=[], approaches=[], reviews=[], transitions=transitions)
            score = replace(score, agent_info={"policy": {"visual_multifloor": visual}})
        rows.append(score)
    with MetricsLogger(directory, cfg, argv=["pytest"]) as logger:
        for result in rows:
            logger.log(result)
        logger.finish(summarise(rows))
    return str(directory)


def test_paired_complete_manifests_preserve_failures_and_signed_flips(tmp_path):
    release = write_release(tmp_path, MP3D_V1, {SCENE: [row(), row(position=(1., 3.5, 2.)), row(position=(1., -2., 2.))]})
    off = write_comparison(tmp_path / "off", release, "off")
    active = write_comparison(tmp_path / "active", release, "active")
    ids = release.episode_ids()
    output = tmp_path / "comparison.json"
    assert report.main(["A=" + off, "F=" + active, "--episodes-dir", str(release.episodes_dir),
                        "--levels-csv", "none", "--resamples", "100", "--json", str(output)]) == 0
    data = json.loads(output.read_text())
    assert data["episodes"] == 3 and data["group_sizes"]["down"] == data["group_sizes"]["up"] == 1
    pair = data["paired"]["F"]["all"]
    assert pair["wins"] == [ids[1]] and pair["losses"] == [ids[0]] and pair["sr_points"] == 0
    assert data["per_arm"]["F"]["all"]["errors"] == 1 and data["errors"]["F"] == [ids[2]]
    metrics = data["outcomes"]["F"]
    assert metrics["storey_2"]["useful"]["rate"] == metrics["direction_correct"]["rate"] == 1.
    assert metrics["arrival_by_sign"]["up"]["rate"] is None and metrics["arrival_by_sign"]["down"]["rate"] == 1.
    assert metrics["cost_mae"] == 3. and metrics["over_upper"]["rate"] == 1.
    assert metrics["annotations"]["precision"]["rate"] is None and "n/a" in report.render(data)
    assert pair == report.report([("A", off), ("F", active)], episodes_dir=release.episodes_dir,
                                 levels_csv=None, resamples=100)["paired"]["F"]["all"]
    mismatch = write_comparison(tmp_path / "mismatch", release, "active", seed=99)
    with pytest.raises(ValueError, match="mismatched"):
        report.report([("A", off), ("F", mismatch)], episodes_dir=release.episodes_dir)
    short = write_comparison(tmp_path / "short", release, "active", count=2)
    with pytest.raises(ValueError, match="episode IDs"):
        report.report([("A", off), ("F", short)], episodes_dir=release.episodes_dir)
    (tmp_path / "short" / "summary.json").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        report.report([("A", off), ("F", short)], episodes_dir=release.episodes_dir)


def test_annotations_match_each_visible_entry_once():
    rows = {"test": {"confirmations": [dict(step=1, floor_id=0, direction=1, portal_id=i, entry=(.2*i, 0., 0.))
                                       for i in range(2)]}}
    label = dict(floor_id=0, direction=1, entry=(0., 0.), visible=True)
    stats = report.annotation_scores(rows, {"test": [label, dict(label, visible=False)]})
    assert stats["precision"]["rate"] == .5 and stats["recall"]["rate"] == 1.
