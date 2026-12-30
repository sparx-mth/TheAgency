"""Load an object-search campaign: the queue's progress.txt and each finished run's logs.

A run directory holds drone_<id>.jsonl (a sample every 2 s), search_<id>.json for every drone that stopped on
the find, stuck_<id>.jsonl, config.yaml (its search section names the target) and target.txt.
Crashed runs (progress line "bad") are listed but not loaded.
"""
from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import yaml

PROGRESS_LINE = re.compile(r"^\S+ \S+ (done|bad)\s+s(\d+)_(\S+) -> (\S+) (.*)$")


@dataclass(frozen=True)
class QueueEntry:
    round: int
    target: str
    run_id: str
    outcome: str   # "found", "not found" or "crashed: ..."


@dataclass(frozen=True)
class SearchRun:
    run_id: str
    round: int
    target: str
    target_xy: Tuple[float, float]   # GT bridge frame, m
    start_t: float                   # first drone sample, epoch s
    end_t: float                     # last drone sample, epoch s
    find_t: Optional[float]          # first search_<id>.json, epoch s
    seen_by: Tuple[str, ...]
    samples: Dict[str, List[dict]]   # drone id -> drone_<id>.jsonl records
    stuck: List[dict]
    fleet_travel_to_find_m: Optional[float]

    @property
    def found(self) -> bool:
        return self.find_t is not None

    @property
    def search_end_t(self) -> float:
        return self.find_t if self.found else self.end_t


def parse_progress(path: str) -> List[QueueEntry]:
    entries = []
    with open(path) as f:
        for line in f:
            match = PROGRESS_LINE.match(line.strip())
            if match:
                _, round_number, target, run_id, outcome = match.groups()
                entries.append(QueueEntry(int(round_number), target, run_id, outcome.strip()))
    return entries


def read_jsonl(path: str) -> List[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def drone_id(path: str, prefix: str) -> str:
    return os.path.basename(path)[len(prefix):].split(".")[0]


def read_samples(run_dir: str) -> Dict[str, List[dict]]:
    samples = {drone_id(p, "drone_"): read_jsonl(p) for p in sorted(glob.glob(os.path.join(run_dir, "drone_*.jsonl")))}
    if not samples or not all(samples.values()):
        raise ValueError("%s: no drone samples" % run_dir)
    return samples


def read_searches(run_dir: str) -> List[dict]:
    searches = []
    for path in sorted(glob.glob(os.path.join(run_dir, "search_*.json"))):
        with open(path) as f:
            searches.append(json.load(f))
    return searches


def read_target_xy(run_dir: str) -> Tuple[float, float]:
    with open(os.path.join(run_dir, "config.yaml")) as f:
        search = yaml.safe_load(f).get("search")
    if not search or "target" not in search:
        raise ValueError("%s: config.yaml has no search target" % run_dir)
    return float(search["target"][0]), float(search["target"][1])


def load_run(run_dir: str, entry: QueueEntry) -> SearchRun:
    with open(os.path.join(run_dir, "target.txt")) as f:
        named = f.read().strip()
    if named != entry.target:
        raise ValueError("%s: target.txt says %r, progress.txt %r" % (run_dir, named, entry.target))
    samples = read_samples(run_dir)
    searches = read_searches(run_dir)
    if (entry.outcome == "found") != bool(searches):
        raise ValueError("%s: progress says %r but %d search files" % (run_dir, entry.outcome, len(searches)))
    stuck = [r for p in sorted(glob.glob(os.path.join(run_dir, "stuck_*.jsonl"))) for r in read_jsonl(p)]
    first = min(searches, key=lambda s: s["t"]) if searches else None
    return SearchRun(
        run_id=entry.run_id, round=entry.round, target=entry.target, target_xy=read_target_xy(run_dir),
        start_t=min(s[0]["t"] for s in samples.values()), end_t=max(s[-1]["t"] for s in samples.values()),
        find_t=first["t"] if first else None, seen_by=tuple(first["seen_by"]) if first else (),
        samples=samples, stuck=stuck,
        fleet_travel_to_find_m=round(sum(s["travel_m"] for s in searches), 2) if searches else None)


def load_campaign(campaign_dir: str) -> Tuple[List[SearchRun], List[QueueEntry]]:
    """Finished runs in queue order, and the crashed entries left out."""
    entries = parse_progress(os.path.join(campaign_dir, "progress.txt"))
    finished = [e for e in entries if e.outcome in ("found", "not found")]
    crashed = [e for e in entries if e.outcome.startswith("crashed")]
    unknown = [e for e in entries if e not in finished and e not in crashed]
    if unknown:
        raise ValueError("progress.txt: unknown outcomes %s" % [(e.run_id, e.outcome) for e in unknown])
    runs = [load_run(os.path.join(campaign_dir, "logs", e.run_id), e) for e in finished]
    return runs, crashed
