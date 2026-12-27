"""Per-drone and radio metrics as JSON lines, and the run summary the comparison reads.

CLI:  python -m sparx_agency.tasks.planning.falcon_fleet.metrics RUN_DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from typing import Dict, List, Optional

import numpy as np
import yaml


class MetricsLog:
    """Appends one JSON object per line; flushes each line so a killed run keeps its data."""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._file = open(path, "a")

    def write(self, **record) -> None:
        self._file.write(json.dumps(record, separators=(",", ":")) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def read(path: str) -> List[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def time_to_fraction(samples: List[dict], key: str, fraction: float) -> Optional[float]:
    """Seconds until `key` first reaches `fraction` of its final value; None if never sampled."""
    if not samples:
        return None
    final = samples[-1][key]
    for sample in samples:
        if sample[key] >= fraction * final:
            return sample["t"] - samples[0]["t"]
    return None


def summarize(run_dir: str) -> Dict[str, object]:
    drones = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "drone_*.jsonl"))):
        samples = read(path)
        if not samples:
            continue
        last = samples[-1]
        drones[last["drone"]] = {
            "travel_m": round(last["travel_m"], 1), "own_known_m2": round(last["own_known_m2"], 1),
            "merged_known_m2": round(last["merged_known_m2"], 1), "final_mode": last["mode"],
            "t_merged_80pct_s": time_to_fraction(samples, "merged_known_m2", 0.8),
        }
    radio_path = os.path.join(run_dir, "radio.jsonl")
    radio = read(radio_path)[-1] if os.path.exists(radio_path) else {}
    curve = union_over_time(run_dir)
    known = union_known_m2(run_dir)
    area = explore_area_m2(run_dir)
    return {"drones": drones, "fleet_travel_m": round(sum(d["travel_m"] for d in drones.values()), 1),
            "fleet_known_m2": known, "explore_area_m2": area,
            "explore_area_fraction": round(known / area, 3) if known is not None and area else None,
            "overlap_fraction": overlap_fraction(run_dir),
            "union_by_time_m2": curve,
            "time_to_union_s": {str(a): time_to_reach(curve, a) for a in UNION_THRESHOLDS_M2}, "radio": radio}


UNION_THRESHOLDS_M2 = (250, 400, 550)


def _map(run_dir: str) -> dict:
    path = os.path.join(run_dir, "config.yaml")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return yaml.safe_load(f)["map"]


def _resolution(run_dir: str) -> float:
    return _map(run_dir)["resolution_m"]


def explore_area_m2(run_dir: str) -> Optional[float]:
    box = _map(run_dir).get("explore_box")
    return None if box is None else round((box[2] - box[0]) * (box[3] - box[1]), 1)


def _counted(run_dir: str, grid: np.ndarray) -> np.ndarray:
    """Known cells, inside the explore box when the run had one: the area outside it is not the task."""
    known = grid != -1
    settings = _map(run_dir)
    box = settings.get("explore_box")
    if box is None:
        return known
    ox, oy = settings["origin_xy"]
    resolution = settings["resolution_m"]
    rows, cols = np.indices(grid.shape)
    x = ox + (cols + 0.5) * resolution
    y = oy + (rows + 0.5) * resolution
    return known & (x >= box[0]) & (x <= box[2]) & (y >= box[1]) & (y <= box[3])


def overlap_fraction(run_dir: str) -> Optional[float]:
    """Share of the fleet's known area that two or more drones observed themselves: duplicated effort."""
    paths = sorted(glob.glob(os.path.join(run_dir, "own_map_*.npy")))
    if len(paths) < 2:
        return None
    counts = sum(_counted(run_dir, np.load(p)).astype(np.int16) for p in paths)
    union = int(np.count_nonzero(counts))
    return round(float(np.count_nonzero(counts >= 2)) / union, 3) if union else None


def union_over_time(run_dir: str) -> Dict[int, float]:
    """{t_s: m2} the drones had observed between them, from the per-drone snapshots."""
    by_time: Dict[int, Dict[str, np.ndarray]] = {}
    for path in glob.glob(os.path.join(run_dir, "snapshots", "own_*_*.npz")):
        _, drone, stamp = os.path.basename(path)[:-4].split("_")
        by_time.setdefault(int(stamp) // 30 * 30, {})[drone] = np.load(path)["grid"]
    if not by_time:
        return {}
    cell_m2 = _resolution(run_dir) ** 2
    latest: Dict[str, np.ndarray] = {}
    union = {}
    for t in sorted(by_time):
        latest.update(by_time[t])   # a drone missing a slot keeps its previous map
        known = np.zeros(next(iter(latest.values())).shape, bool)
        for grid in latest.values():
            known |= _counted(run_dir, grid)
        union[t] = round(float(known.sum()) * cell_m2, 1)
    return union


def time_to_reach(curve: Dict[int, float], area_m2: float) -> Optional[int]:
    """First snapshot time the union reached `area_m2`, from the first snapshot; None if never."""
    if not curve:
        return None
    start = min(curve)
    for t in sorted(curve):
        if curve[t] >= area_m2:
            return t - start
    return None


def union_known_m2(run_dir: str) -> Optional[float]:
    """Area any drone observed itself, from the saved own maps; None if none were saved."""
    paths = sorted(glob.glob(os.path.join(run_dir, "own_map_*.npy")))
    if not paths:
        return None
    known = np.zeros(np.load(paths[0]).shape, bool)
    for path in paths:
        known |= _counted(run_dir, np.load(path))
    return round(float(known.sum()) * _resolution(run_dir) ** 2, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize one cooperative-FALCON run")
    parser.add_argument("run_dir")
    print(json.dumps(summarize(parser.parse_args().run_dir), indent=2))


if __name__ == "__main__":
    main()
