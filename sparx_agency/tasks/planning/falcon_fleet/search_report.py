"""Object-search baseline: per target, how often and how fast the fleet found it, and where the time went.

CLI:  python -m sparx_agency.tasks.planning.falcon_fleet.search_report CAMPAIGN_DIR --zones ZONES.yaml [--json OUT]
Time to find is a Kaplan-Meier curve: a run that ends unfound is censored at its end, not counted as a failure.
No-gain streaks are replayed from the logs (own map grows under MIN_GAIN_M2 in NO_GAIN_WINDOW_S on local targets),
reconstructing the rule of the no-gain escape; they are an estimate, not the flown rule's own count.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from sparx_agency.tasks.planning.falcon_fleet.search_runs import SearchRun, load_campaign
from sparx_agency.tasks.planning.falcon_fleet.sphera_zones import ZoneObject, load_zones

NO_GAIN_WINDOW_S = 25.0
MIN_GAIN_M2 = 2.0
LOCAL_TARGET_SOURCE = "falcon"
LANDMARK_RADIUS_M = 6.0


def kaplan_meier(times: Sequence[float], found: Sequence[bool]) -> List[Tuple[float, float]]:
    """Steps (t, share still unfound after t), one per distinct find time."""
    survival, curve = 1.0, []
    for t in sorted({t for t, f in zip(times, found) if f}):
        at_risk = sum(1 for other in times if other >= t)
        finds = sum(1 for other, f in zip(times, found) if f and other == t)
        survival *= 1.0 - finds / at_risk
        curve.append((round(t, 1), round(survival, 4)))
    return curve


def survival_quantile(curve: List[Tuple[float, float]], share_found: float) -> Optional[float]:
    """First time by which share_found of the runs had found the target; None when never reached."""
    for t, survival in curve:
        if survival <= 1.0 - share_found + 1e-9:
            return t
    return None


def samples_until(samples: List[dict], until_t: float) -> List[dict]:
    return [s for s in samples if s["t"] <= until_t]


def xy_at(samples: List[dict], t: float) -> Tuple[float, float]:
    """Pose interpolated at t: samples are 2 s apart and a drone closing in moves ~1 m between them."""
    before = samples_until(samples, t)[-1]
    after = next((s for s in samples if s["t"] > t), before)
    span = after["t"] - before["t"]
    share = (t - before["t"]) / span if span > 0 else 0.0
    return tuple(round(b + share * (a - b), 2) for b, a in zip(before["pose"][:2], after["pose"][:2]))


def finder_view(run: SearchRun) -> Optional[dict]:
    """Where the first drone to see the target was, and how far from the target's centre."""
    if not run.found:
        return None
    finder = run.seen_by[0]
    x, y = xy_at(run.samples[finder], run.find_t)
    return {"drone": finder, "xy": [x, y],
            "range_m": round(math.hypot(x - run.target_xy[0], y - run.target_xy[1]), 2)}


def is_local(sample: dict) -> bool:
    target = sample.get("target")
    return bool(target) and target[2] == LOCAL_TARGET_SOURCE


def no_gain_flags(samples: List[dict], window_s: float, min_gain_m2: float) -> List[bool]:
    """Per sample: the last window_s were all on local targets and grew the own map under min_gain_m2."""
    flags, run_start = [], None
    for i, sample in enumerate(samples):
        if not is_local(sample):
            run_start = None
            flags.append(False)
            continue
        run_start = i if run_start is None else run_start
        back = next((j for j in range(i, run_start - 1, -1) if sample["t"] - samples[j]["t"] >= window_s), None)
        flags.append(back is not None and sample["own_known_m2"] - samples[back]["own_known_m2"] < min_gain_m2)
    return flags


def no_gain_streaks(samples: List[dict], window_s: float = NO_GAIN_WINDOW_S,
                    min_gain_m2: float = MIN_GAIN_M2) -> List[Tuple[float, float]]:
    """(start, end) of each stretch the escape would have fired on; end - start is time it could have cut."""
    streaks, start = [], None
    flags = no_gain_flags(samples, window_s, min_gain_m2)
    for sample, flagged, nxt in zip(samples, flags, flags[1:] + [False]):
        start = sample["t"] if flagged and start is None else start
        if start is not None and not nxt:
            streaks.append((start, sample["t"]))
            start = None
    return streaks


def landmark_dwell(samples: List[dict], landmarks: List[ZoneObject], radius_m: float) -> Dict[str, float]:
    """Seconds spent within radius_m of each landmark; each sample holds until the next one."""
    dwell = Counter()
    for sample, nxt in zip(samples, samples[1:]):
        x, y = sample["pose"][0], sample["pose"][1]
        for landmark in landmarks:
            if math.hypot(x - landmark.xy[0], y - landmark.xy[1]) <= radius_m:
                dwell[landmark.name] += nxt["t"] - sample["t"]
    return dict(dwell)


def run_time_use(run: SearchRun, landmarks: List[ZoneObject]) -> dict:
    """Drone-seconds of the search (start to find or end) and what they went to."""
    searching = {d: samples_until(s, run.search_end_t) for d, s in run.samples.items()}
    streaks = [st for s in searching.values() for st in no_gain_streaks(s)]
    dwell = Counter()
    for s in searching.values():
        dwell.update(landmark_dwell(s, landmarks, LANDMARK_RADIUS_M))
    return {"drone_s": sum(s[-1]["t"] - s[0]["t"] for s in searching.values()),
            "no_gain_streaks": len(streaks), "no_gain_s": sum(end - start for start, end in streaks),
            "stuck_events": sum(1 for r in run.stuck if r["t"] <= run.search_end_t),
            "landmark_dwell_s": dict(dwell)}


def target_summary(runs: List[SearchRun]) -> dict:
    times = [(r.find_t if r.found else r.end_t) - r.start_t for r in runs]
    curve = kaplan_meier(times, [r.found for r in runs])
    found = [r for r in runs if r.found]
    travel = [r.fleet_travel_to_find_m for r in found]
    views = [finder_view(r) for r in found]
    return {"runs": len(runs), "found": len(found), "found_share": round(len(found) / len(runs), 3),
            "median_s": survival_quantile(curve, 0.5), "p90_s": survival_quantile(curve, 0.9),
            "fleet_travel_to_find_m_median": round(statistics.median(travel), 1) if travel else None,
            "found_by": dict(Counter(v["drone"] for v in views)),
            "find_range_m_median": round(statistics.median(v["range_m"] for v in views), 2) if views else None,
            "survival": curve}


def sum_time_use(uses: List[dict]) -> dict:
    dwell = Counter()
    for use in uses:
        dwell.update(use["landmark_dwell_s"])
    totals = {k: round(sum(u[k] for u in uses), 1) for k in ("drone_s", "no_gain_streaks", "no_gain_s", "stuck_events")}
    totals["landmark_dwell_s"] = {k: round(v, 1) for k, v in dwell.most_common()}
    return totals


def report(campaign_dir: str, zones_path: str) -> dict:
    runs, crashed = load_campaign(campaign_dir)
    landmarks = [z for z in load_zones(zones_path) if z.target is None]
    uses = {r.run_id: run_time_use(r, landmarks) for r in runs}
    targets = sorted({r.target for r in runs})
    return {
        "finished_runs": len(runs), "crashed_runs": [c.run_id for c in crashed],
        "rule": {"no_gain_window_s": NO_GAIN_WINDOW_S, "min_gain_m2": MIN_GAIN_M2, "landmark_radius_m": LANDMARK_RADIUS_M},
        "targets": {t: target_summary([r for r in runs if r.target == t]) for t in targets},
        "time_use": {t: sum_time_use([uses[r.run_id] for r in runs if r.target == t]) for t in targets},
        "runs": [{"run": r.run_id, "round": r.round, "target": r.target, "found": r.found,
                  "time_s": round(r.search_end_t - r.start_t, 1), "seen_by": list(r.seen_by),
                  "fleet_travel_to_find_m": r.fleet_travel_to_find_m, "finder": finder_view(r), **uses[r.run_id]}
                 for r in runs]}


def print_tables(result: dict) -> None:
    print("%d finished runs, %d crashed (left out)\n" % (result["finished_runs"], len(result["crashed_runs"])))
    print("%-16s %7s %8s %8s %10s %9s  %s" % ("target", "found", "median", "p90", "travel_m", "range_m", "found by"))
    for name, t in result["targets"].items():
        print("%-16s %3d/%-3d %8s %8s %10s %9s  %s" % (
            name, t["found"], t["runs"], t["median_s"], t["p90_s"], t["fleet_travel_to_find_m_median"],
            t["find_range_m_median"], t["found_by"]))
    print("\n%-16s %9s %8s %10s %6s  %s" % ("target", "drone_s", "no-gain", "no-gain_s", "stuck", "top landmark dwell s"))
    for name, use in result["time_use"].items():
        top = ", ".join("%s %.0f" % kv for kv in list(use["landmark_dwell_s"].items())[:3])
        print("%-16s %9.0f %8d %10.0f %6d  %s" % (
            name, use["drone_s"], use["no_gain_streaks"], use["no_gain_s"], use["stuck_events"], top))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign_dir")
    parser.add_argument("--zones", required=True)
    parser.add_argument("--json", help="write the full result here")
    args = parser.parse_args()
    result = report(args.campaign_dir, args.zones)
    print_tables(result)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
