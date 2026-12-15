"""Tests for the train-only MP3D detector threshold sweep summarizer."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.summarize_threshold_sweep import (
    render_markdown,
    summarize_sweep,
)

HEADER = [
    "episode_id", "scene_id", "target_category", "success", "spl", "soft_spl",
    "distance_to_goal_m", "steps", "path_length_m", "termination", "agent_error",
]


def _write_scene(scene_dir: Path, *, split: str, rows, closed_conf: float, open_conf: float) -> None:
    scene_dir.mkdir(parents=True, exist_ok=True)
    run_meta = {
        "split": split,
        "services": {
            "detector": {
                "metadata": {
                    "backend": "closed_open",
                    "detector_config": {
                        "closed": {"conf_thresh": closed_conf},
                        "open_vocab_config": {"conf_thresh": open_conf},
                    },
                }
            }
        },
    }
    (scene_dir / "run.json").write_text(json.dumps(run_meta), encoding="utf-8")
    with (scene_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        writer.writerows(rows)


def test_summarize_sweep_computes_overall_and_coco_vs_open_metrics(tmp_path):
    arm_a = tmp_path / "dfine_0p40_open_0p05"
    _write_scene(
        arm_a / "scene1",
        split="train",
        closed_conf=0.40,
        open_conf=0.05,
        rows=[
            ["s1/1", "s1", "chair", 1, 0.80, 0.80, 0.05, 50, 5.0, "stop", ""],
            ["s1/2", "s1", "sofa", 0, 0.00, 0.20, 3.50, 30, 3.0, "stop", ""],
            ["s1/3", "s1", "cabinet", 1, 0.50, 0.50, 0.08, 100, 10.0, "stop", ""],
            ["s1/4", "s1", "bathtub", 0, 0.00, 0.10, 4.00, 500, 25.0, "step_limit", ""],
        ],
    )
    arm_b = tmp_path / "dfine_0p50_open_0p05"
    _write_scene(
        arm_b / "scene1",
        split="train",
        closed_conf=0.50,
        open_conf=0.05,
        rows=[
            ["s1/1", "s1", "chair", 1, 0.90, 0.90, 0.04, 40, 4.0, "stop", ""],
            ["s1/2", "s1", "sofa", 1, 0.60, 0.60, 0.09, 80, 8.0, "stop", ""],
            ["s1/3", "s1", "cabinet", 1, 0.50, 0.50, 0.08, 100, 10.0, "stop", ""],
            ["s1/4", "s1", "bathtub", 0, 0.00, 0.10, 4.00, 500, 25.0, "step_limit", ""],
        ],
    )

    summary = summarize_sweep(tmp_path)
    assert [row["arm"] for row in summary] == ["dfine_0p40_open_0p05", "dfine_0p50_open_0p05"]

    a, b = summary
    assert a["closed_conf"] == pytest.approx(0.40)
    assert a["open_conf"] == pytest.approx(0.05)
    assert a["episodes"] == 4
    assert a["sr"] == pytest.approx(0.50)
    assert a["spl"] == pytest.approx(0.325)
    assert a["wrong_stop_rate"] == pytest.approx(0.25)
    assert a["timeout_rate"] == pytest.approx(0.25)
    assert a["coco"]["episodes"] == 2
    assert a["coco"]["sr"] == pytest.approx(0.50)
    assert a["open"]["episodes"] == 2
    assert a["open"]["sr"] == pytest.approx(0.50)

    assert b["sr"] == pytest.approx(0.75)
    assert b["wrong_stop_rate"] == pytest.approx(0.0)
    assert b["coco"]["sr"] == pytest.approx(1.0)

    table = render_markdown(summary)
    assert "dfine_0p50_open_0p05" in table
    assert "COCO SR" in table and "Open SR" in table


def test_summarize_sweep_refuses_non_train_split(tmp_path):
    arm = tmp_path / "dfine_0p45_open_0p05"
    _write_scene(
        arm,
        split="val",
        closed_conf=0.45,
        open_conf=0.05,
        rows=[["s1/1", "s1", "chair", 1, 0.80, 0.80, 0.05, 50, 5.0, "stop", ""]],
    )
    with pytest.raises(ValueError, match="train"):
        summarize_sweep(tmp_path)


def test_summarize_sweep_rejects_empty_root(tmp_path):
    with pytest.raises(ValueError, match="No completed sweep arms"):
        summarize_sweep(tmp_path)
