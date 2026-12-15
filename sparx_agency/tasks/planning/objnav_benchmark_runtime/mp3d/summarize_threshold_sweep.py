"""Summarize MP3D train-split detector threshold sweeps (never tunes on val)."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from sparx_agency.core.mapping.detection.dfine import coco_label_for_prompt


def _find_split(meta: Dict[str, Any]) -> Optional[str]:
    if isinstance(meta.get("split"), str):
        return meta["split"]
    for key in ("dataset", "protocol"):
        sub = meta.get(key)
        if isinstance(sub, dict) and isinstance(sub.get("split"), str):
            return sub["split"]
    return None


def _extract_thresholds(meta: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    det_cfg = (
        meta.get("services", {})
        .get("detector", {})
        .get("metadata", {})
        .get("detector_config", {})
    )
    if not isinstance(det_cfg, dict):
        return None, None
    closed = det_cfg.get("closed", {})
    open_cfg = det_cfg.get("open_vocab_config", {})
    closed_conf = closed.get("conf_thresh") if isinstance(closed, dict) else None
    open_conf = open_cfg.get("conf_thresh") if isinstance(open_cfg, dict) else None
    if open_conf is None and "conf_thresh" in det_cfg and closed_conf is None:
        open_conf = det_cfg.get("conf_thresh")
    return (
        None if closed_conf is None else float(closed_conf),
        None if open_conf is None else float(open_conf),
    )


def _scene_dirs(arm_dir: Path) -> List[Path]:
    if (arm_dir / "episodes.csv").is_file():
        return [arm_dir]
    return sorted(p for p in arm_dir.iterdir() if p.is_dir() and (p / "episodes.csv").is_file())


def _bucket_metrics(rows: Sequence[Dict[str, str]]) -> Dict[str, Any]:
    count = len(rows)
    if count == 0:
        return {"episodes": 0, "sr": 0.0, "spl": 0.0, "wrong_stop_rate": 0.0, "timeout_rate": 0.0, "mean_steps": 0.0}
    successes = sum(int(r["success"]) for r in rows)
    spl = sum(float(r["spl"]) for r in rows) / count
    wrong_stops = sum(1 for r in rows if int(r["success"]) == 0 and r["termination"] == "stop")
    timeouts = sum(1 for r in rows if r["termination"] == "step_limit")
    mean_steps = sum(float(r["steps"]) for r in rows) / count
    return {
        "episodes": count,
        "sr": successes / count,
        "spl": spl,
        "wrong_stop_rate": wrong_stops / count,
        "timeout_rate": timeouts / count,
        "mean_steps": mean_steps,
    }


def _summarize_arm(arm_dir: Path) -> Dict[str, Any]:
    scenes = _scene_dirs(arm_dir)
    if not scenes:
        raise ValueError("Arm %s has no episodes.csv" % (arm_dir,))
    rows: List[Dict[str, str]] = []
    closed_conf: Optional[float] = None
    open_conf: Optional[float] = None
    for scene in scenes:
        run_json = scene / "run.json"
        if not run_json.is_file():
            raise ValueError("Missing run.json in %s; cannot verify train split" % (scene,))
        meta = json.loads(run_json.read_text(encoding="utf-8"))
        split = _find_split(meta)
        if split != "train":
            raise ValueError("Threshold sweep calibration requires split='train', got %r in %s" % (split, run_json))
        c_conf, o_conf = _extract_thresholds(meta)
        if closed_conf is None:
            closed_conf = c_conf
        if open_conf is None:
            open_conf = o_conf
        with (scene / "episodes.csv").open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    coco_rows = [r for r in rows if coco_label_for_prompt(r["target_category"]) is not None]
    open_rows = [r for r in rows if coco_label_for_prompt(r["target_category"]) is None]
    summary = _bucket_metrics(rows)
    summary.update(
        arm=arm_dir.name,
        closed_conf=closed_conf,
        open_conf=open_conf,
        coco=_bucket_metrics(coco_rows),
        open=_bucket_metrics(open_rows),
    )
    return summary


def summarize_sweep(sweep_root: Path) -> List[Dict[str, Any]]:
    """Summarize every completed arm under ``sweep_root`` (train split only)."""
    root = Path(sweep_root)
    if not root.is_dir():
        raise ValueError("Sweep root is not a directory: %s" % (root,))
    arms = [p for p in sorted(root.iterdir()) if p.is_dir() and _scene_dirs(p)]
    if not arms:
        raise ValueError("No completed sweep arms found under %s" % (root,))
    return [_summarize_arm(arm) for arm in arms]


def render_markdown(rows: Iterable[Dict[str, Any]]) -> str:
    """Format sweep summaries as a compact Markdown table."""
    lines = [
        "| Arm | D-FINE conf | Open conf | Eps | SR | SPL | Wrong STOP | Timeout | COCO SR | Open SR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        d_conf = "-" if r["closed_conf"] is None else "%.2f" % r["closed_conf"]
        o_conf = "-" if r["open_conf"] is None else "%.2f" % r["open_conf"]
        lines.append(
            "| %s | %s | %s | %d | %.1f%% | %.1f%% | %.1f%% | %.1f%% | %.1f%% (%d) | %.1f%% (%d) |"
            % (
                r["arm"], d_conf, o_conf, r["episodes"],
                100.0 * r["sr"], 100.0 * r["spl"], 100.0 * r["wrong_stop_rate"], 100.0 * r["timeout_rate"],
                100.0 * r["coco"]["sr"], r["coco"]["episodes"],
                100.0 * r["open"]["sr"], r["open"]["episodes"],
            )
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize MP3D train-split detector threshold sweep.")
    parser.add_argument("sweep_root", type=Path, help="Directory containing sweep arm subdirectories")
    parser.add_argument("--json", type=Path, default=None, help="Optional path to write JSON summary")
    args = parser.parse_args(argv)
    rows = summarize_sweep(args.sweep_root)
    print(render_markdown(rows))
    if args.json is not None:
        args.json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
