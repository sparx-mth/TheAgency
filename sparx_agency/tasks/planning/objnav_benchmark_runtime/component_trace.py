"""Decision-time diagnostics. Never feed evaluator telemetry back into the policy."""

from itertools import zip_longest

PANEL_HEIGHT = 180
TIMING = {"seconds", "duration_ns", "action_seconds", "solve_ms", "detector_ms", "inference_ms"}


def stable(value):
    if isinstance(value, dict):
        return {k: stable(v) for k, v in value.items() if k not in TIMING}
    if isinstance(value, (list, tuple)):
        return [stable(v) for v in value]
    return value


def io(inputs, outputs):
    return {"input": inputs, "output": outputs}


def snapshot(row, episode, target, *, solves=None, events=None, dtg=None, revision=None):
    """Project a recorded decision into component boundaries, not synthetic calls."""
    m = row["method"]
    search = m.get("search") or {}
    nodes = search.get("frontier_nodes") or []
    closing = m.get("target_closing") or {}
    native = closing.get("trace") or {}
    sensors = native.get("sensors") or {}
    detector = native.get("detector") or {}
    command = row.get("command") or {}
    decision = row["decision"]
    pose = row["pose"]
    counters = m.get("control_counters") or {}
    scores = {str(n["id"]): n.get("probability") for n in nodes}
    evidence = {str(n["id"]): n.get("frames") for n in nodes}
    depth = sensors.get("depth")
    calls = (row.get("audit") or {}).get("http")
    verification = native.get("verification") or {}
    pointnav = native.get("pointnav")
    components = {
        "observation": io({"target": target}, {"pose": pose, "sensors": sensors, "rgb": detector.get("rgb")}),
        "depth": io(depth, native.get("filtered_depth")),
        "detector": io(
            {"rgb": detector.get("rgb"), "target": target}, native.get("detector", m.get("detections"))
        ),
        "segmentation": io(detector.get("targets"), native.get("segmentation")),
        "memory": io(
            {
                "depth": native.get("filtered_depth"),
                "pose": native.get("camera_to_episode"),
                "masks": native.get("segmentation"),
            },
            native.get("memory", m.get("objects")),
        ),
        "blip": io({"target": target, "rgb": detector.get("rgb")}, native.get("similarities")),
        "verification": io(
            {k: verification.get(k) for k in ("capture_step", "score", "reads")},
            {"result": verification.get("result"), "confirmed": closing.get("confirmed")},
        ),
        "mapping": io(
            {"pose": pose, "depth": depth}, {"floor": m.get("floor_id"), "changes": m.get("map_changes")}
        ),
        "floor_guard": io(
            {"pose": pose, "floor": m.get("floor_id")},
            {
                "atlas": m.get("floor_atlas"),
                "transition": m.get("transition"),
                "guard": (m.get("map_changes") or {}).get("guard_detail"),
            },
        ),
        "extraction": io({"pose": pose, "floor": m.get("floor_id")}, search.get("accessible_frontiers")),
        "registry": io(
            search.get("accessible_frontiers"),
            {
                "geometry": row.get("frontier_geometry"),
                "anchors": {str(n["id"]): n.get("anchor_xy") for n in nodes},
            },
        ),
        "views": io({"ids": list(scores), "step": row["step"]}, evidence),
        "ledger": io(
            evidence,
            {
                "events": events,
                "state": {str(n["id"]): [n.get("state"), n.get("score_revision")] for n in nodes},
            },
        ),
        "vlm": io(
            {"target": target, "frames": evidence},
            {"active_scores": scores, "calls_total": counters.get("frontier_vlm")},
        ),
        "rpt": io(
            {"active_scores": scores, "pose": pose},
            {
                "solves": solves,
                "order": search.get("order"),
                "calls_total": counters.get("rpt"),
                "current": search.get("current"),
            },
        ),
        "route": io(
            {"pose": pose, "goal": search.get("committed_goal")},
            {"path": m.get("planned_path"), "calls_total": counters.get("astar")},
        ),
        "fallback": io({"current": search.get("current")}, m.get("fallback")),
        "closing": io(
            {"confirmed": closing.get("confirmed"), "range_m": closing.get("range_m")},
            {k: closing.get(k) for k in ("phase", "active", "last_release", "failure")},
        ),
        "handoff": io(
            {
                "mode": native.get("mode"),
                "goal_xy": native.get("goal_xy"),
                "previous_near_m": native.get("previous_near_m"),
            },
            {k: native.get(k) for k in ("kind", "delegated", "rejection", "stop", "native_action")},
        ),
        "pointnav": io(
            None
            if pointnav is None
            else [{k: v for k, v in call.items() if k not in ("action", "hidden")} for call in pointnav],
            {
                "calls": None
                if pointnav is None
                else [
                    {k: v for k, v in call.items() if k in ("action", "hidden", "reset")} for call in pointnav
                ]
            },
        ),
        "tracking": io(
            {"pose": pose, "path": m.get("planned_path")}, {"command": command, "camera": m.get("camera")}
        ),
        "action": io({"state": m.get("state"), "command": command}, decision["action"]),
        "controller": io({"state": m.get("state")}, decision.get("info")),
    }
    issues = []
    if len(scores) != len(nodes):
        issues.append("duplicate frontier ID")
    for key, value in scores.items():
        if value is not None and (type(value) not in (float, int) or not 0 <= value <= 1):
            issues.append("invalid probability: " + key)
    if verification.get("capture_step") is not None and verification["capture_step"] != row["step"] - 1:
        issues.append("verification did not use the previous frame")
    if native.get("step", row["step"]) != row["step"]:
        issues.append("native step mismatch")
    for solve in solves or []:
        order = solve.get("order") or []
        if len(order) != len(set(order)):
            issues.append("duplicate solver destination")
    if command.get("stop") and decision["action"] != "STOP":
        issues.append("STOP command not emitted")
    if closing.get("failure"):
        issues.append("closing reported failure")
    for call in calls or []:
        path = call.get("path", "unknown")
        name = "service:" + path
        record = components.setdefault(name, io([], []))
        record["input"].append(
            {
                k: call[k]
                for k in (
                    "inputs",
                    "server_inputs",
                    "model",
                    "messages",
                    "options",
                    "jpeg_sha256",
                    "decoded_sha256",
                )
                if k in call
            }
        )
        record["output"].append(
            {k: call[k] for k in ("status", "outputs", "reply", "score", "error") if k in call}
        )
        if call.get("status") != 200:
            issues.append("service failure: " + path)
    return {
        "schema": "component-io/1",
        "episode": episode,
        "target": target,
        "step": row["step"],
        "revision": revision,
        "components": stable(components),
        "issues": issues,
        "evaluation": {"distance_to_goal_m": dtg},
        "http_captured": calls is not None,
    }


def compare(left, right):
    """Report the first input/output difference per component, including missing steps."""
    first = {}
    for index, (a, b) in enumerate(zip_longest(left, right)):
        if a is None or b is None:
            first.setdefault("length", index)
            break
        if any(a[k] != b[k] for k in ("episode", "target", "step")) or a["step"] != index:
            raise ValueError("Unaligned episode, target or step")
        x, y = a["components"], b["components"]
        for name in sorted(x.keys() | y.keys()):
            for field in ("input", "output"):
                if name not in x or name not in y or x[name][field] != y[name][field]:
                    first.setdefault(name + "." + field, index)
        if a["evaluation"] != b["evaluation"]:
            first.setdefault("evaluation", index)
    return first


def panel(event, width=1600, difference=""):
    import cv2
    import numpy as np

    def num(value):
        return "-" if value is None else f"{float(value):.3f}"

    def count(value):
        return "-" if value is None else len(value)

    c = event["components"]

    def out(key):
        return c[key]["output"]

    pose = out("observation")["pose"]
    det = out("detector") or {}
    scores = out("vlm")["active_scores"]
    rpt = out("rpt")
    check = c["verification"]
    handoff = out("handoff")
    reason = handoff["stop"] or handoff["rejection"] or handoff["kind"] or "-"
    latest = (out("ledger")["events"] or [{}])[-1]
    bid = f"F{latest['node_id']}={num(latest.get('probability'))}" if latest else "no new score"
    match = difference or " / ".join(event["issues"]) or "No flagged checks"
    lines = [
        f"{event['revision']} | {event['episode']} | {event['target']} | step {event['step']} | {match}",
        f"Pose {num(pose.get('x'))}, {num(pose.get('y'))} -> floor {out('mapping')['floor']} | map changes {(out('mapping')['changes'] or {}).get('changed')} | frontiers {count(out('extraction'))} -> IDs {len(scores)}",
        f"Views -> VLM {bid} | scored {sum(v is not None for v in scores.values())} | RPT* {str(rpt['order'])[:35]} -> {rpt['current']} | path points {count(out('route')['path'])}",
        f"RGB -> target boxes {count(det.get('targets')) if isinstance(det, dict) else count(det)} -> masks {count(out('segmentation'))} | BLIP frame {check['input']['capture_step']} score {num(check['input']['score'])} -> {check['output']['result'] or 'no verification'} | confirmed {check['output']['confirmed']}",
        f"Range {num(c['closing']['input']['range_m'])} m | GT {num(event['evaluation']['distance_to_goal_m'])} m | {reason} | PointNav events {count(out('pointnav')['calls'])} | {c['action']['input']['state']} -> {out('action')}",
    ]
    image = np.full((PANEL_HEIGHT, width, 3), (36, 26, 19), dtype=np.uint8)
    for i, line in enumerate(lines):
        color = (60, 175, 255) if i == 0 and (difference or event["issues"]) else (220, 235, 235)
        scale = min(0.75, (width - 32) / max(1, cv2.getTextSize(line, 0, 1, 2)[0][0]))
        cv2.putText(image, line, (14, 29 + 35 * i), 0, scale, color, 1, cv2.LINE_AA)
    return image
