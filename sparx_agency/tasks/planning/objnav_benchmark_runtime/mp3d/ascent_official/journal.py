"""Completed episodes on disk: the run's checkpoint, and its aggregate."""
from __future__ import annotations

import json
import os
from pathlib import Path


def read(path):
    """Rows of one JSONL journal. A line torn by a power cut is not a finished episode."""
    rows = []
    if Path(path).exists():
        for line in Path(path).read_text(errors="replace").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                print("journal: dropping a torn line in %s" % path, flush=True)
    return rows


def repair(folder):
    """Rewrite journals without torn lines, so the next append starts on its own line. No writer may be alive."""
    for path in Path(folder).glob("*.jsonl"):
        text = "".join(json.dumps(row) + "\n" for row in read(path))
        if text != path.read_text(errors="replace"):
            write_atomic(path, text)


def write_atomic(path, text):
    temporary = Path(str(path) + ".tmp")
    with open(temporary, "w") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def finished(folder):
    """``{(scene, episode_id): row}``. The first record of an episode wins; it is never re-run."""
    rows = {}
    for path in sorted(Path(folder).glob("*.jsonl")):
        for row in read(path):
            rows.setdefault((row["scene"], str(row["episode_id"])), row)
    return rows


def pending(folder, episodes):
    done = finished(folder)
    return {scene: [i for i in ids if (scene, i) not in done]
            for scene, ids in episodes.items() if any((scene, i) not in done for i in ids)}


def mean(rows, key):
    return sum(float(r[key]) for r in rows) / len(rows) if rows else 0.0


def grouped(rows, key):
    groups = {}
    for row in rows:
        groups.setdefault(str(row.get(key)), []).append(row)
    return {name: (len(g), mean(g, "success"), mean(g, "spl")) for name, g in sorted(groups.items())}
