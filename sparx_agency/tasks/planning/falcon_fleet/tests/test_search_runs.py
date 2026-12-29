import json

import pytest
import yaml

from sparx_agency.tasks.planning.falcon_fleet.search_runs import load_campaign, parse_progress

PROGRESS = """\
2026-12-28 14:22:24 start s01_Toilet_2_2 (try 1)
2026-12-28 14:25:34 done  s01_Toilet_2_2 -> run_a found
2026-12-28 14:26:51 start s01_Target_Enemy (try 1)
2026-12-28 14:38:27 done  s01_Target_Enemy -> run_b not found
2026-12-28 15:14:30 bad   s02_Target_Soldier -> run_c crashed: R3.log
2026-12-28 15:14:31 restarting sphera (reset failed twice)
"""


def sample(t, x=0.0, known=0.0, travel=0.0, target=None):
    return {"t": t, "pose": [x, 0.0, 1.5, 0.0], "own_known_m2": known, "travel_m": travel, "target": target}


def write_run(campaign, run_id, target, samples_by_drone, searches=(), stuck=()):
    run_dir = campaign / "logs" / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "target.txt").write_text(target + "\n")
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"search": {"label": "x", "target": [3.0, 4.0, 0.9]}}))
    for drone, samples in samples_by_drone.items():
        (run_dir / ("drone_%s.jsonl" % drone)).write_text("".join(json.dumps(s) + "\n" for s in samples))
    for search in searches:
        (run_dir / ("search_%s.json" % search["drone"])).write_text(json.dumps(search))
    (run_dir / "stuck_R1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in stuck))


def campaign_dir(tmp_path, progress=PROGRESS):
    (tmp_path / "progress.txt").write_text(progress)
    drones = {"R1": [sample(100.0), sample(110.0, travel=5.0)], "R2": [sample(101.0), sample(112.0, travel=7.0)]}
    write_run(tmp_path, "run_a", "Toilet_2_2", drones, searches=[
        {"t": 111.0, "drone": "R1", "seen_by": ["R2"], "at": [3.0, 4.0], "travel_m": 5.0},
        {"t": 110.5, "drone": "R2", "seen_by": ["R2"], "at": [3.0, 4.0], "travel_m": 6.5}],
        stuck=[{"t": 105.0}])
    write_run(tmp_path, "run_b", "Target_Enemy", drones)
    return tmp_path


def test_progress_lines_keep_round_target_and_outcome(tmp_path):
    (tmp_path / "progress.txt").write_text(PROGRESS)
    entries = parse_progress(str(tmp_path / "progress.txt"))
    assert [(e.round, e.target, e.run_id, e.outcome) for e in entries] == [
        (1, "Toilet_2_2", "run_a", "found"), (1, "Target_Enemy", "run_b", "not found"),
        (2, "Target_Soldier", "run_c", "crashed: R3.log")]


def test_finished_runs_load_and_crashed_ones_are_listed_apart(tmp_path):
    runs, crashed = load_campaign(str(campaign_dir(tmp_path)))
    assert [c.run_id for c in crashed] == ["run_c"]
    found, unfound = runs
    assert found.found and found.find_t == 110.5 and found.seen_by == ("R2",)
    assert found.fleet_travel_to_find_m == 11.5 and found.target_xy == (3.0, 4.0)
    assert (found.start_t, found.end_t, found.search_end_t) == (100.0, 112.0, 110.5)
    assert len(found.stuck) == 1
    assert not unfound.found and unfound.search_end_t == 112.0


def test_a_found_run_without_search_files_is_an_error(tmp_path):
    progress = PROGRESS.replace("run_b not found", "run_b found")
    with pytest.raises(ValueError, match="search files"):
        load_campaign(str(campaign_dir(tmp_path, progress)))


def test_an_unknown_outcome_is_an_error(tmp_path):
    progress = PROGRESS.replace("run_b not found", "run_b timed out")
    with pytest.raises(ValueError, match="unknown outcomes"):
        load_campaign(str(campaign_dir(tmp_path, progress)))
