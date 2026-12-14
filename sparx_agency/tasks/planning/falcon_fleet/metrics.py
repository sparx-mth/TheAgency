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
    return {"drones": drones, "fleet_travel_m": round(sum(d["travel_m"] for d in drones.values()), 1),
            "fleet_known_m2": union_known_m2(run_dir), "radio": radio}


def union_known_m2(run_dir: str) -> Optional[float]:
    """Area any drone observed itself, from the saved own maps; None if none were saved."""
    paths = sorted(glob.glob(os.path.join(run_dir, "own_map_*.npy")))
    if not paths:
        return None
    with open(os.path.join(run_dir, "config.yaml")) as f:
        resolution = yaml.safe_load(f)["map"]["resolution_m"]
    known = np.zeros(np.load(paths[0]).shape, bool)
    for path in paths:
        known |= np.load(path) != -1
    return round(float(known.sum()) * resolution ** 2, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize one cooperative-FALCON run")
    parser.add_argument("run_dir")
    print(json.dumps(summarize(parser.parse_args().run_dir), indent=2))


if __name__ == "__main__":
    main()
