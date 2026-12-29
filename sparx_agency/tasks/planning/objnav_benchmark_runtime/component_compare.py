"""Compare component journals, or use an original ASCENT observer folder as the left side."""

import argparse
import json
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

from sparx_agency.core.planning.objnav.types.actions import DiscreteAction
from .component_review import extract, read
from .component_trace import compare, io, stable


def ascent(folder):
    identity = json.loads((folder / "identity.json").read_text())
    calls = defaultdict(list)
    for entry in read(folder / "http.jsonl"):
        calls[entry["step"]].append(entry)
    for step, (decision, result) in enumerate(
        zip_longest(read(folder / "decisions.jsonl"), read(folder / "outcomes.jsonl"))
    ):
        if (
            not decision
            or not result
            or decision["step"] != step
            or result["step"] != step
            or decision["target"] != identity["target"]
            or decision["action"] != result["action"]
        ):
            raise ValueError(f"Invalid ASCENT alignment at step {step}")
        components = {
            "action": io(None, DiscreteAction(decision["action"]).name),
            "observation": io(
                {"target": decision["target"]}, {"gps": decision["gps"], "compass": decision["compass"]}
            ),
            "detected": io(None, decision["detected"]),
        }
        for call in calls.pop(step, []):
            entry = components.setdefault("service:" + call["path"], io(None, []))
            entry["output"].append({"status": call["status"], "score": call.get("score")})
        yield dict(
            schema="component-io/1",
            episode=identity["episode_id"],
            target=identity["target"],
            step=step,
            revision="ASCENT observer",
            components=components,
            evaluation={"post_action_distance_m": result["distance"], "success": result["success"]},
        )
    if calls:
        raise ValueError("Orphan ASCENT service records")


def shared(left, right):
    first = None
    rows = []
    for index, (a, b) in enumerate(zip_longest(left, right)):
        for event in (a, b):
            if event and event["step"] != index:
                raise ValueError("Non-contiguous trace")
        if a and b and (a["episode"], a["target"]) != (b["episode"], b["target"]):
            raise ValueError("Episode or target mismatch")
        x, y = (e["components"] if e else {} for e in (a, b))
        actions = [c.get("action", {}).get("output") for c in (x, y)]
        prefix = first is None and bool(a and b)
        if first is None and actions[0] != actions[1]:
            first = index
        native = [v["score"] for v in x.get("service:/blip2itm", {}).get("output", [])]
        zson = [v["score"] for v in (y.get("blip", {}).get("output") or [])]
        rows.append(
            dict(
                step=index,
                same_prior_actions=prefix,
                ascent_action=actions[0],
                zson_action=actions[1],
                ascent_blip=native,
                zson_blip=zson,
                blip_equal_at_4dp=([round(v, 4) for v in native] == [round(v, 4) for v in zson])
                if prefix and native and zson and None not in native + zson
                else None,
            )
        )
    if not rows or not rows[0]["same_prior_actions"]:
        raise ValueError("Missing decisions")
    return dict(
        first_action_difference=first,
        steps=rows,
        limitation="Same prior actions do not prove equal sensor inputs. Missing evidence is not a match.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    native = args.left.is_dir() and (args.left / "decisions.jsonl").exists()
    args.output.mkdir(parents=True, exist_ok=False)
    paths = []
    for name, source in [("left", args.left), ("right", args.right)]:
        events = (
            read(source)
            if source.is_file()
            else (ascent(source) if native and name == "left" else extract(source))
        )
        path = args.output / (name + ".jsonl")
        with path.open("w") as stream:
            for event in events:
                stream.write(json.dumps(event, allow_nan=False) + "\n")
        if not path.stat().st_size:
            raise ValueError("Empty input")
        paths.append(path)
    left, right = paths
    if native:
        result = shared(read(left), read(right))
    else:
        result = {"first_differences": compare(read(left), read(right)), "first_call_differences": {}}
        for a, b in zip(read(left), read(right)):
            x, y = a.get("calls", {}), b.get("calls", {})
            for k in x.keys() | y.keys():
                if stable(x.get(k)) != stable(y.get(k)):
                    result["first_call_differences"].setdefault(k, a["step"])
    (args.output / "diff.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
