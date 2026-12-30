"""Check model/stage ownership, resumable episode journals, and full-split comparison rows."""
from __future__ import annotations

import copy
import csv
import json
import os
import time

from sparx_agency.tasks.planning.objnav_benchmark.results_io import EpisodeRecord, write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_runtime import BASE, MP3D, TAGS, TRANSPORT, URL, slots

REFERENCE = MP3D / "results/mp3d_v1_val_4090"
TOTAL = 2195
SCENES = 11


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    write_atomically(path, json.dumps(data, indent=2, sort_keys=True))


def stage_dir(root, tag):
    return root / (f"{1 + TAGS.index(tag):02d}_" + tag.replace(":", "_"))


def own_stage(out, answers, tag, manifest):
    marker = out / "stage.json"
    wanted = dict(model=tag, manifest_sha256=manifest, baseline=BASE, transport=TRANSPORT, split="mp3d-v1-val",
                  slots=slots(tag), vision_think=False if tag.startswith("gemma4:") else None,
                  context=4096, output_tokens=32, answers=str(answers), llm_url=URL, shard_episodes=20)
    out.mkdir(parents=True, exist_ok=True)
    if marker.exists():
        if read(marker) != wanted:
            raise ValueError(f"refusing changed stage identity at {marker}")
    elif any(out.iterdir()) or (answers.exists() and any(answers.iterdir())):
        raise ValueError(f"refusing unowned results or answers: {out}, {answers}")
    else:
        save(marker, wanted)


def check_config(cfg, ref, tag, digest, answers):
    """The entire recorded method must match, except explicit transport/model identity fields."""
    for key in ("protocol", "protocol_id", "runtime", "seed", "renderer", "perception", "kinematics", "recording",
                "lean_records", "publishable", "split"):
        if cfg[key] != ref[key]:
            raise ValueError(f"{tag}: {key} differs from the 7B reference")
    wanted = copy.deepcopy(ref["method"])
    wanted["llm"].update(model=tag, reasoning_model=tag, base_url=URL, num_gpu=None)  # already resident external server
    if tag.startswith("gemma4:"):
        wanted["llm"]["vision_think"] = False
    wanted["frontier_search"]["model"] = tag
    wanted["llm_answers"]["record"] = str(answers)
    identity = cfg["method"]["llm_identity"]
    if (identity["model"] != tag or identity["reasoning_model"] != tag or set(identity["models"]) != {tag}
            or identity["digest"] != digest or identity["models"][tag]["digest"] != digest):
        raise ValueError(f"{tag}: VLM identity does not match private manifest {digest}")
    wanted["llm_identity"] = identity
    if cfg["method"] != wanted:
        keys = [k for k in wanted.keys() | cfg["method"].keys() if wanted.get(k) != cfg["method"].get(k)]
        raise ValueError(f"{tag}: method differs from reference in {sorted(keys)}")
    plan = cfg["gpu_plan"]
    if plan["warnings"] or {p["component"]: p["device"] for p in plan["placements"]} != {
            "llm": "gpu", "habitat": "gpu", "yolo": "cpu"}:
        raise ValueError(f"{tag}: unsafe device placement; see gpu_plan.json")


def repair_tails(out, *, pattern="*/shard_*/episodes.jsonl"):
    """Only under the supervisor lock with no workers. Never drop a committed line or hide interior corruption."""
    for path in out.glob(pattern):
        with path.open("rb+") as f:
            if not f.seek(0, os.SEEK_END):
                continue
            f.seek(-1, os.SEEK_END)
            if f.read() == b"\n":
                continue
            f.seek(0)
            tail = f.read().rsplit(b"\n", 1)[-1]
            try:
                row = json.loads(tail)
            except (ValueError, UnicodeDecodeError):
                backup = path.with_suffix(f".torn-{time.time_ns()}")
                backup.write_bytes(tail)
                f.truncate(f.tell() - len(tail))
                print(f"saved uncommitted tail to {backup}; retry only that episode", flush=True)
            else:
                EpisodeRecord.from_row(row)  # syntactically valid but inconsistent: refuse, never erase it
                f.write(b"\n")
                print(f"restored missing newline to complete row in {path}", flush=True)
            f.flush()
            os.fsync(f.fileno())


def progress(out):
    """Only shard journals; merged scene rows are copies, not additional episodes."""
    done = errors = 0
    for path in out.glob("*/shard_*/progress.json"):
        record = read(path)
        done += record["done"]
        errors += record["overall"].get("agent_errors", 0)
    return done, errors


def result(out, reference, tag, digest, answers):
    """None while unfinished. A claimed completion must match every historical episode, once, error-free."""
    path = out / "campaign_summary.json"
    if not path.exists() or read(path).get("complete") is not True:
        return None
    summary = read(path)
    if (summary["episodes"], summary["scenes_with_rows"], summary["dataset_version"], summary["split"],
        summary["overall"]["n_episodes"], summary["scenes_unfinished"]) != (TOTAL, SCENES, "v1", "val", TOTAL, []):
        raise ValueError(f"inconsistent full-split summary at {path}")
    with (reference / "episodes.csv").open(newline="") as f:
        expected = {r["episode_id"]: (r["scene_id"], r["target_category"]) for r in csv.DictReader(f)}
    ref = read(reference / "run.json")["config"]
    seen = set()
    for rows in out.glob("*/episodes.jsonl"):
        cfg = read(rows.parent / "run.json")["config"]
        check_config(cfg, ref, tag, digest, answers)
        if not cfg["starts_validated"] or cfg["excluded_unreachable_episode_ids"]:
            raise ValueError(f"invalid episode selection in {rows.parent}")
        with rows.open() as f:
            for line in f:
                r = json.loads(line)
                eid = r["episode_id"]
                if (eid in seen or expected.get(eid) != (r["scene_id"], r["target_category"])
                        or r["agent_error"] or r["termination"] == "agent_error" or rows.parent.name != r["scene_id"]):
                    raise ValueError(f"duplicate, foreign or invalid result {eid} in {rows}")
                seen.add(eid)
    if len(seen) != TOTAL or seen != set(expected):
        raise ValueError(f"expected all {TOTAL} reference identities at {out}, found {len(seen)}")
    return summary["overall"]


def comparison(root, records):
    lines = ["# MP3D v1 val – ground-truth perception (non-publishable)", "",
             "Verified full splits only; the 7B row is the historical reference.", "",
             "| Frontier VLM | Episodes | SR | SPL | SoftSPL | DTG (m) |", "|---|---:|---:|---:|---:|---:|"]
    for tag, row in records.items():
        lines.append(f"| `{tag}` | {row['n_episodes']} | {row['success_rate']:.4f} | {row['spl']:.4f} | "
                     f"{row['soft_spl']:.4f} | {row['distance_to_goal_m']:.3f} |")
    write_atomically(root / "comparison.md", "\n".join(lines))
