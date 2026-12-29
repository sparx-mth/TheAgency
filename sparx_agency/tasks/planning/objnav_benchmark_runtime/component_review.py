"""Export comparable component snapshots from paired ZSON recordings."""

import argparse
import csv
import json
import subprocess
import time
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

from .component_trace import PANEL_HEIGHT, compare, panel, snapshot


def extract(run):
    episode = json.loads((run / "episodes.jsonl").read_text())
    policy = episode["agent_info"]["policy"]
    revision = json.loads((run / "run.json").read_text())["git"]
    (trace,) = (run / "recordings").glob("*/steps.jsonl")
    with (trace.parent / "trajectory.csv").open() as stream:
        trajectory = list(csv.DictReader(stream))
    history = defaultdict(list)
    for node_id, record in policy["frontier_search"]["nodes"].items():
        for entry in record["history"]:
            history[entry["step"]].append(dict(entry, node_id=node_id))
    previous = 0
    solves = policy["solver_records"]
    with trace.open() as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            if row["step"] != index or int(trajectory[index]["step"]) != index:
                raise ValueError(f"Unaligned decision {index} in {run}")
            serial = row["method"]["control_counters"]["rpt"]
            if not previous <= serial <= len(solves):
                raise ValueError("Invalid solver counter")
            dtg = trajectory[index]["distance_to_goal_m"]
            yield snapshot(
                row,
                episode["episode_id"],
                episode["target_category"],
                revision=revision,
                dtg=float(dtg) if dtg else None,
                solves=solves[previous:serial],
                events=history[index],
            )
            previous = serial
    if previous != len(solves) or index + 1 != episode["steps"]:
        raise ValueError(f"Incomplete trace in {run}")


def save_trace(run, dest):
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for event in extract(run):
            stream.write(json.dumps(event, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(dest)


def read(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def annotate(source, output, left, right):
    import numpy as np

    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", source]
        )
    )["streams"][0]
    width, frames = probe["width"], int(probe["nb_frames"])
    tmp = output.with_suffix(".partial.mp4")
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-threads",
        "2",
        "-i",
        source,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{PANEL_HEIGHT}",
        "-r",
        probe["r_frame_rate"],
        "-i",
        "-",
        "-filter_complex",
        "[0:v][1:v]vstack=inputs=2:shortest=1",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        tmp,
    ]
    blank = np.zeros((PANEL_HEIGHT, width // 2, 3), dtype=np.uint8)
    count = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for a, b in zip_longest(read(left), read(right)):
            count += 1
            if a and b:
                x, y = a["components"], b["components"]
                keys = sorted(x.keys() | y.keys())
                changed = [k for k in keys if x.get(k) != y.get(k)]
                label = "DIFF: " + ", ".join(changed[:4]) if changed else ""
            else:
                label = "Other run ended"
            strip = np.hstack([panel(event, width // 2, label) if event else blank for event in (a, b)])
            proc.stdin.write(strip.tobytes())
        if not count <= frames <= count + 2:
            raise ValueError("Video frame count does not align with recorded decisions")
        for _ in range(frames - count):
            proc.stdin.write(strip.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed")
    tmp.replace(output)


def export(batch, video):
    dest = batch / "component_io"
    dest.mkdir(exist_ok=True)
    results = []
    page = [
        '<meta charset="utf-8"><title>Component comparison</title>',
        "<style>body{background:#101721;color:white;font:18px system-ui;margin:3%}a{color:skyblue}video{width:100%}</style>",
        "<h1>Original (left) vs refactored (right)</h1><p>Aligned by decision. DIFF marks differing component snapshots, not necessarily a different action. A finished side holds its final frame.</p>",
    ]
    rows = json.loads((batch / "comparison.json").read_text())
    for row in rows:
        source = batch / row["video"]
        folder = dest / source.stem
        folder.mkdir(exist_ok=True)
        paths = []
        for name in ("parent", "current"):
            path = folder / (name + ".jsonl")
            if not path.exists():
                save_trace(batch / source.stem / name, path)
            paths.append(path)
        first = compare(read(paths[0]), read(paths[1]))
        result = dict(
            episode=row["episode"],
            target=row["target"],
            first_differences=first,
            actions_equal="action.output" not in first and "length" not in first,
            outcomes_equal=row["original"] == row["refactored"],
            issues={p.stem: [[e["step"], e["issues"]] for e in read(p) if e["issues"]] for p in paths},
        )
        results.append(result)
        (folder / "diff.json").write_text(json.dumps(result, indent=2))
        output = folder / "comparison.mp4"
        if video and not output.exists():
            annotate(source, output, *paths)
        label = "same actions" if result["actions_equal"] else "action divergence"
        page.append(f"<h3>{source.stem} | {label}</h3>")
        page.extend(f'<a href="{source.stem}/{f.name}">{f.name}</a> ' for f in paths + [folder / "diff.json"])
        if output.exists():
            page.append(f'<video controls preload="none" src="{source.stem}/comparison.mp4"></video>')
        if len(results) == len(rows) or not (dest / "index.html").exists():
            for filename, data in [
                ("index.html", "\n".join(page)),
                ("report.json", json.dumps(results, indent=2)),
            ]:
                tmp = dest / (filename + ".tmp")
                tmp.write_text(data)
                tmp.replace(dest / filename)
        print(source.stem, label, len(first), flush=True)
    return len(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--follow", action="store_true", help="Wait for all pairs listed in sample.json")
    args = parser.parse_args()
    expected = len(json.loads((args.batch / "sample.json").read_text())) if args.follow else 0
    completed = -1
    while completed < expected:
        try:
            available = len(json.loads((args.batch / "comparison.json").read_text()))
        except (FileNotFoundError, json.JSONDecodeError):
            if not args.follow:
                raise
            available = 0
        if available and available != completed:
            completed = export(args.batch, args.video)
        if not args.follow:
            break
        if completed < expected:
            time.sleep(20)
