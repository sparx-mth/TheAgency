import json
import math

import pytest

from sparx_agency.tasks.planning.falcon_fleet.stuck_report import nearest_known, off_axis_bin, report


def record(off_deg, ahead, source="falcon"):
    return {"push_off_camera_rad": math.radians(off_deg), "map_ahead_0.2_0.4_0.6m": ahead,
            "target": [0.0, 0.0, source]}


def test_off_axis_bins_are_symmetric_and_cover_a_reverse_push():
    assert off_axis_bin(record(10, [0, 0, 0])) == "0-30 deg"
    assert off_axis_bin(record(-75, [0, 0, 0])) == "60-90 deg"
    assert off_axis_bin(record(180, [0, 0, 0])) == "90-180 deg"


@pytest.mark.parametrize("ahead,expected", [
    ([0, 0, 0], "free"), ([0, -1, 100], "unknown"), ([100, 0, 0], "occupied"), ([0, None, 0], "off_map")])
def test_nearest_known_names_what_the_push_ran_into(ahead, expected):
    assert nearest_known(record(0, ahead)) == expected


def test_report_counts_per_drone_run(tmp_path):
    run = tmp_path / "run1"
    run.mkdir()
    flying = lambda mode: json.dumps({"flight_state": 1, "mode": mode}) + "\n"
    (run / "drone_d1.jsonl").write_text(flying("planned") + flying("waiting") + '{"flight_state": 0}\n')
    (run / "drone_d2.jsonl").write_text(flying("relocating") + flying("exhausted"))
    lines = [record(70, [0, -1, -1]), record(5, [0, 0, 0], "frontier"), record(80, [-1, -1, -1])]
    (run / "stuck_d1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    summary = report([str(tmp_path)])
    assert summary["stuck_events"] == 3 and summary["per_drone_run"] == 1.5
    assert summary["trapped_fraction"] == 0.5   # 2 of 4 flying samples, the landed one ignored
    assert summary["by_push_off_camera"] == {"60-90 deg": 2, "0-30 deg": 1}
    assert summary["by_map_ahead"] == {"unknown": 2, "free": 1}
    assert summary["by_target_source"] == {"falcon": 2, "frontier": 1}
