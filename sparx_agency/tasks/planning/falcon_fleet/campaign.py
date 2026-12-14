"""Summarize a sharing-on vs sharing-off campaign: per arm, and paired by spawn pair and repeat.

CLI:  python -m sparx_agency.tasks.planning.falcon_fleet.campaign CAMPAIGN_DIR
Each run dir is <stamp>_sharing-<on|off> holding config.yaml, summary.json and trial.txt ("<pair> <repeat>").
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
from typing import Dict, List, Optional

METRICS = ("fleet_known_m2", "fleet_travel_m", "m2_per_m")


def load_runs(campaign_dir: str) -> List[dict]:
    runs = []
    for run_dir in sorted(glob.glob(os.path.join(campaign_dir, "*_sharing-*"))):
        summary_path, trial_path = os.path.join(run_dir, "summary.json"), os.path.join(run_dir, "trial.txt")
        if not (os.path.exists(summary_path) and os.path.exists(trial_path)):
            continue   # a run killed before it summarized
        summary = json.load(open(summary_path))
        pair, repeat = open(trial_path).read().split()
        known, travel = summary["fleet_known_m2"], summary["fleet_travel_m"]
        runs.append({"run": os.path.basename(run_dir), "arm": run_dir.rsplit("-", 1)[1],
                     "pair": pair, "repeat": int(repeat), "fleet_known_m2": known, "fleet_travel_m": travel,
                     "m2_per_m": None if not known or not travel else round(known / travel, 2),
                     "bytes": sum(summary["radio"].get("sent_bytes", {}).values())})
    return runs


def describe(values: List[Optional[float]]) -> dict:
    present = [v for v in values if v is not None]
    if not present:
        return {"n": 0}
    spread = statistics.stdev(present) if len(present) > 1 else 0.0
    return {"n": len(present), "mean": round(statistics.mean(present), 1), "sd": round(spread, 1),
            "min": min(present), "max": max(present)}


def paired_differences(runs: List[dict]) -> Dict[str, dict]:
    """on minus off for every (pair, repeat) both arms completed."""
    by_key = {(r["pair"], r["repeat"], r["arm"]): r for r in runs}
    keys = sorted({(r["pair"], r["repeat"]) for r in runs})
    result = {}
    for metric in METRICS:
        diffs = [by_key[(p, k, "on")][metric] - by_key[(p, k, "off")][metric] for p, k in keys
                 if (p, k, "on") in by_key and (p, k, "off") in by_key
                 and by_key[(p, k, "on")][metric] is not None and by_key[(p, k, "off")][metric] is not None]
        stats = describe(diffs)
        stats["on_better"] = sum(d > 0 for d in diffs) if metric != "fleet_travel_m" else None
        result[metric] = stats
    return result


def summarize(campaign_dir: str) -> dict:
    runs = load_runs(campaign_dir)
    arms = {arm: {m: describe([r[m] for r in runs if r["arm"] == arm]) for m in METRICS + ("bytes",)}
            for arm in ("on", "off")}
    return {"runs": runs, "arms": arms, "paired_on_minus_off": paired_differences(runs)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a cooperative-FALCON campaign")
    parser.add_argument("campaign_dir")
    args = parser.parse_args()
    summary = summarize(args.campaign_dir)
    with open(os.path.join(args.campaign_dir, "campaign_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    for run in summary["runs"]:
        print("%-28s %-3s %-6s r%d  known %7s m2  travel %6s m  %5s m2/m" % (
            run["run"], run["arm"], run["pair"], run["repeat"], run["fleet_known_m2"], run["fleet_travel_m"],
            run["m2_per_m"]))
    print(json.dumps({"arms": summary["arms"], "paired_on_minus_off": summary["paired_on_minus_off"]}, indent=2))


if __name__ == "__main__":
    main()
