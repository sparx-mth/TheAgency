"""What the drones got stuck on, across one or more run directories.

CLI:  python -m sparx_agency.tasks.planning.falcon_fleet.stuck_report DIR [DIR ...]
Groups stuck events by how far the push pointed off the camera axis and by what
the map held just ahead: unknown means the camera never looked there, free means
the 2.5D band missed a real obstacle, occupied means the planner routed into it.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import Counter
from typing import Dict, List

OFF_AXIS_BINS_DEG = ((0, 30), (30, 60), (60, 90), (90, 181))
CELL_NAMES = {-1: "unknown", 0: "free", 100: "occupied", None: "off_map"}


def stuck_records(directories: List[str]) -> List[dict]:
    records = []
    for directory in directories:
        for path in glob.glob(os.path.join(directory, "**", "stuck_*.jsonl"), recursive=True):
            with open(path) as f:
                records += [json.loads(line) for line in f if line.strip()]
    return records


def run_count(directories: List[str]) -> int:
    return sum(len(glob.glob(os.path.join(d, "**", "drone_*.jsonl"), recursive=True)) for d in directories)


TRAPPED_MODES = ("waiting", "exhausted")


def trapped_fraction(directories: List[str]) -> float:
    """Share of flying samples a drone spent with no reachable frontier of its own."""
    flying = trapped = 0
    for directory in directories:
        for path in glob.glob(os.path.join(directory, "**", "drone_*.jsonl"), recursive=True):
            with open(path) as f:
                samples = [json.loads(line) for line in f if line.strip()]
            for sample in samples:
                if sample.get("flight_state") == 1:
                    flying += 1
                    trapped += sample.get("mode") in TRAPPED_MODES
    return round(trapped / flying, 3) if flying else 0.0


def off_axis_bin(record: dict) -> str:
    degrees = abs(math.degrees(record["push_off_camera_rad"]))
    for low, high in OFF_AXIS_BINS_DEG:
        if low <= degrees < high:
            return "%d-%d deg" % (low, min(high, 180))
    raise ValueError("push angle %r outside [0, 180]" % degrees)


def nearest_known(record: dict) -> str:
    """The first cell ahead that is not free, else free: what the push ran into on the map."""
    cells = record["map_ahead_0.2_0.4_0.6m"]
    for cell in cells:
        if cell != 0:
            return CELL_NAMES.get(cell, str(cell))
    return "free"


def report(directories: List[str]) -> Dict[str, object]:
    records = stuck_records(directories)
    drone_runs = run_count(directories)
    return {"stuck_events": len(records), "drone_runs": drone_runs,
            "per_drone_run": round(len(records) / drone_runs, 2) if drone_runs else None,
            "trapped_fraction": trapped_fraction(directories),
            "by_push_off_camera": dict(Counter(off_axis_bin(r) for r in records)),
            "by_map_ahead": dict(Counter(nearest_known(r) for r in records)),
            "by_target_source": dict(Counter(r["target"][2] for r in records))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directories", nargs="+")
    print(json.dumps(report(parser.parse_args().directories), indent=2))


if __name__ == "__main__":
    main()
