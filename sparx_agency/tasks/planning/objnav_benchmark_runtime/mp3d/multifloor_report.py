"""Offline, strictly paired MP3D visual-storey report. Never constructs a policy or rescales success."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from sparx_agency.core.common.file_digest import sha256_of
from sparx_agency.tasks.planning.objnav_benchmark.records import EpisodeRecord
from sparx_agency.tasks.planning.objnav_benchmark.results_io import strict_loads, write_atomically
from sparx_agency.tasks.planning.objnav_benchmark.run_info import read_run_info
from sparx_agency.tasks.planning.objnav_benchmark.stats import mcnemar_exact_p
from .ascent_pair_report import digest, require
from .protocol import protocol_for
from .report import _method_identity
from .single_storey_failures import recordings_by_episode
from .storey_report import (DEFAULT_EPISODES_DIR, DEFAULT_LEVELS_CSV, DEFAULT_STOREY_M, group_summary,
                            parse_arms, storey_facts, trajectory_transitions)

VERSION = "visual-multifloor/v1"
SEED = 17


def _read(path):
    return strict_loads(path.read_text(encoding="utf-8"))


def _directories(root):
    """Use the complete merged scene once, never also its shard copies."""
    if (root / "run.json").is_file():
        return [root]
    scenes = {p.parent for name in ("run.json", "episodes.jsonl", "summary.json")
              for p in root.glob("*/" + name)}
    if (root / "campaign.json").exists():
        campaign = _read(root / "campaign.json")
        requested = {root / entry["scene"] for entry in campaign["runs"]}
        require(len(requested) == campaign["scenes"] == len(campaign["runs"]) and requested == scenes
                and all(entry["returncode"] == 0 for entry in campaign["runs"]),
                "%s: unfinished campaign or missing scenes" % root)
    if (root / "shard_plan.json").exists():
        plan = _read(root / "shard_plan.json")
        require(scenes == {root / scene for scene in plan["scenes"]}, "%s: incomplete shard merge" % root)
    require(bool(scenes), "no finished MP3D run in %s" % root)
    return sorted(scenes)


def _identity(config):
    method = deepcopy(_method_identity(config["method"]))
    policy = deepcopy(config["policy"])
    visual = method.get("visual_multifloor")
    expected = protocol_for("v1").with_split(config["protocol"]["split"])
    require(config["protocol"] == asdict(expected) and not config.get("excluded_unreachable_episode_ids")
            and config.get("perception", "service") == "service" and not config.get("policy_inputs")
            and method["pipeline_variant"] == "rpt" and method["detector"]["metadata"]["backend"] == "ascent"
            and method["target_closing"]["method"] == "ascent" and method["segmenter"]["model"] == "mobile_sam.pt"
            and method["llm_identity"]["digest"] and method["llm"]["seed"] == config["seed"]
            and not config["lean_records"] and config["recording"]["enabled"] and not config["recording"]["video"],
            "expected full log-only MP3D v1 ASCENT service arms, without oracle inputs or exclusions")
    treatment = {"mode": "off", "strategy": "off", "priors": "none", "allow_return": False}
    visual_common, scene, assets = None, None, {}
    if visual is not None:
        require(visual == policy.get("visual_multifloor") and visual["version"] == VERSION
                and visual["mode"] in ("shadow", "active"), "method and policy treatment disagree")
        treatment = {k: visual[k] for k in treatment}
        require(treatment["strategy"] in ("fixed200", "exhaustion", "geometric", "semantic", "terminal")
                and treatment["priors"] in ("none", "ascent_floor", "ascent_room", "ascent_both")
                and type(treatment["allow_return"]) is bool
                and (treatment["strategy"] == "terminal"
                     or (not treatment["allow_return"] and treatment["priors"] == "none"))
                and not (treatment["allow_return"] and treatment["priors"] != "none"), "mixed comparison arm")
        visual_common = deepcopy(visual)
        for key in (*treatment, "training_statistics"):
            visual_common.pop(key)
        services = visual_common["services"]
        assets = services.pop("prior_assets")
        meta = services["rednet"]["metadata"]
        scene = meta.pop("scene")
        require(meta["receipt"]["sha256"] and meta["stair_class_id"] == 17 and meta["preprocessing"] == "rednet-rgbd-v1"
                and services["stair_threshold"] == .6 and services["segmenter"] == method["segmenter"]
                and services["detector"] == method["detector"] and services["vlm"] == method["llm_identity"]
                and bool(scene) == (treatment["priors"] in ("ascent_room", "ascent_both"))
                and bool(assets) == visual["training_statistics"] == (treatment["priors"] != "none"),
                "unpaired RedNet, prior or perception identity")
    for block in (method, policy):
        require(block.pop("visual_multifloor", None) == visual and not block["ground_truth_semantics"]
                and block["ground_truth_stairs"] is False and block["target_closing"]["method"] == "ascent"
                and block.pop("allow_stair_traversal") == block["adaptation"].pop("allow_stair_traversal")
                == (treatment["mode"] == "active"), "wrong policy, oracle input or traversal permission")
        change = block.pop("floor_change_decision")
        require((change == VERSION) == bool(visual), "missing floor decision provenance")
    require(config["source_sha256"] and method["adaptation"] == policy["adaptation"]
            and method["frontier_search"]["lifecycle"] == policy["frontier_search"]["lifecycle"],
            "missing source or inconsistent policy settings")
    shared = {k: config[k] for k in ("source_sha256", "seed", "protocol", "runtime", "evaluation", "renderer",
                                     "agent_converter", "kinematics", "recording", "starts_validated")}
    shared.update(method=method, policy=policy)
    return treatment, digest(shared), visual_common, scene, assets


def _compact(record, treatment):
    policy = (record.agent_info or {}).get("policy", {})
    visual = policy.get("visual_multifloor") or {}
    if treatment["mode"] != "off" and not record.agent_error:
        require(visual.get("schema") == VERSION and visual.get("shadow") == (treatment["mode"] == "shadow")
                and all(k in visual for k in ("reviews", "portals", "transitions", "approaches", "summary"))
                and visual["summary"]["episode_actions"] == record.steps,
                "missing full decision evidence for " + record.episode_id)
    elif treatment["mode"] == "off":
        require(not visual, "control contains treatment rows")
    summary = visual.get("summary", {})
    reason = summary.get("stop_reason")
    closing = policy.get("target_closing", {})
    if record.stop_called and reason is None:
        reason = {"STOP": "target_stop", "LAST_STEP": "last_step_stop"}.get(closing.get("phase"))
    reviews = visual.get("reviews", [])
    proposals = visual.get("portals", [])
    confirmations = [p["first_confirmed"] for p in proposals if p.get("first_confirmed")]
    vetoes = {r for review in reviews for opt in review["options"] for r in opt.get("vetoes", [])}
    selection = [a for a in visual.get("approaches", ()) if a["kind"] == "SWITCH"]
    transitions = visual.get("transitions", [])
    if treatment["mode"] == "shadow":
        require(not transitions and not selection, "shadow recommendations cannot be executed transitions")
    row = {k: getattr(record, k) for k in ("scene_id", "target_category", "success", "spl", "soft_spl", "steps",
                                           "distance_to_goal_m", "wall_s", "agent_error", "termination", "stop_called")}
    row.update(stop_reason=reason, proposals=len(proposals), confirmations=confirmations,
               prefixes=[r["k"] for r in reviews if r["k"] is not None], vetoes=sorted(vetoes),
               attempts=[a for a in visual.get("attempts", []) if a["viewed"]],
               selected=selection, transitions=transitions, counterfactual=bool(visual.get("shadow")),
               recommendations=Counter(r["action"] for r in reviews))
    return row


def _load(roots, controls):
    rows, recordings, treatments, own = {}, {}, [], {}
    for root in str(roots).split(","):
        root = Path(root).expanduser()
        n_before = len(rows)
        for directory in _directories(root):
            info = read_run_info(directory / "run.json")
            cfg = info["config"]
            ids = cfg.get("selected_episode_ids", [])
            require(ids and len(set(ids)) == len(ids) and info.get("finished_utc")
                    and info.get("n_episodes") == len(ids) == _read(directory / "summary.json")["overall"]["n_episodes"],
                    "%s: incomplete or duplicate selection" % directory)
            treatment, shared, visual, scene, assets = _identity(cfg)
            treatments.append(treatment)
            require(controls.setdefault("common", shared) == shared, "%s: mismatched source, method or protocol" % directory)
            if visual is not None:
                require(controls.setdefault("visual", visual) == visual, "RedNet or visual settings mismatch")
                if scene:
                    require(controls.setdefault("scene", scene) == scene, "Places365 identity mismatch")
                for filename, sha in assets.get("files", {}).items():
                    require(controls.setdefault("priors", {}).setdefault(filename, sha) == sha, "prior asset mismatch")
            dataset = cfg["dataset"]
            files = {Path(f["path"]).name: f.get("sha256") for f in dataset["files"]}
            require(files and all(files.values()), "missing MP3D asset hashes")
            for filename, sha in files.items():
                require(own.setdefault(filename, sha) == sha, "inconsistent scene assets")
            recordings.update(recordings_by_episode(directory))
            # Stream the original, potentially large frame evidence. Keep only the report's scalar subset.
            count = 0
            with (directory / "episodes.jsonl").open() as stream:
                for line in stream:
                    require(line.endswith("\n"), "truncated episode journal")
                    record = EpisodeRecord.from_row(strict_loads(line))
                    key = record.episode_id
                    require(count < len(ids) and key == ids[count] and key not in rows
                            and key.split("/")[0] == record.scene_id and record.agent == cfg["method"]["method"]
                            and (record.benchmark, record.split) == (cfg["protocol"]["benchmark"], cfg["protocol"]["split"]),
                            "duplicate, foreign or reordered ID: " + key)
                    rows[key] = _compact(record, treatment)
                    count += 1
            require(count == len(ids), "%s: missing episode IDs" % directory)
        if (root / "shard_plan.json").is_file():
            require(len(rows) - n_before == _read(root / "shard_plan.json")["episodes"], "incomplete shards")
    require(rows and all(t == treatments[0] for t in treatments), "empty or mixed treatment")
    require(controls.setdefault("dataset", own) == own, "mismatched dataset hashes")
    return rows, recordings, treatments[0]


def _mean(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return float(mean(values)) if values else None


def _quantiles(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return dict(n=len(values), mean=_mean(values),
                p50=float(np.quantile(values, .5)) if values else None,
                p95=float(np.quantile(values, .95)) if values else None)


def _ratio(num, denom):
    return dict(n=int(num), denominator=int(denom), rate=num / denom if denom else None)


def _group(rows, ids):
    group = group_summary(rows, ids)
    for key, value in group.items():
        if isinstance(value, float) and not math.isfinite(value):
            group[key] = None
    if not ids:
        group["sr_ci"] = None
    chosen = [rows[i] for i in ids]
    group.update(wall_s=_quantiles(r["wall_s"] for r in chosen),
                 errors=sum(r["agent_error"] is not None for r in chosen),
                 limits=sum(r["termination"] == "step_limit" for r in chosen),
                 verified_stops=sum(r["stop_reason"] == "target_stop" for r in chosen),
                 budget_stops=sum(r["stop_reason"] == "last_step_stop" for r in chosen),
                 safety_halts=sum(r["stop_reason"] == "SAFE_HALT" for r in chosen))
    return group


def paired(base, other, ids, resamples):
    """Resample whole pairs with identical indices for SR and SPL, including agent errors."""
    if not ids:
        return None
    a, b = ([arm[i]["success"] for i in ids] for arm in (base, other))
    delta = np.array([(float(y) - float(x), other[i]["spl"] - base[i]["spl"])
                      for i, x, y in zip(ids, a, b)], dtype=float) * 100
    rng = np.random.default_rng(SEED)
    means = np.empty((resamples, 2))
    for start in range(0, resamples, 128):
        batch = means[start:start+128]
        batch[:] = delta[rng.integers(len(ids), size=(len(batch), len(ids)))].mean(axis=1)
    intervals = np.quantile(means, [.025, .975], axis=0)
    wins = [key for key, x, y in zip(ids, a, b) if y and not x]
    losses = [key for key, x, y in zip(ids, a, b) if x and not y]
    return dict(n=len(ids), sr_points=float(delta[:, 0].mean()), spl_points=float(delta[:, 1].mean()),
                sr_ci=intervals[:, 0].tolist(), spl_ci=intervals[:, 1].tolist(), mcnemar_p=mcnemar_exact_p(a, b),
                wins=wins, losses=losses, signed_flips=len(wins)-len(losses),
                early_departure_losses=[i for i in losses if any(t["kind"] == "new" and t["commit_step"] < 200
                                                                 for t in other[i]["transitions"])])


def annotation_scores(rows, annotations):
    """Independent visible labels only; nearest-first, one prediction and one label per match."""
    matches = predicted = visible = labelled = 0
    for key, row in rows.items():
        if key not in annotations:
            continue
        labelled += 1
        labels = [a for a in annotations[key] if a["visible"]]
        candidates = sorted(row["confirmations"], key=lambda r: (r["step"], r["portal_id"]))
        proposals = {}
        for item in candidates:
            proposals.setdefault((item["floor_id"], item["direction"], item["portal_id"]), item["entry"][:2])
        predicted += len(proposals)
        visible += len(labels)
        distances = [(math.dist(xy, label["entry"][:2]), node, j)
                     for node, xy in proposals.items() for j, label in enumerate(labels)
                     if node[:2] == (label["floor_id"], label["direction"])]
        used, paired_labels = set(), set()
        for distance, node, j in sorted(distances):
            if distance <= 1. and node not in used and j not in paired_labels:
                used.add(node)
                paired_labels.add(j)
                matches += 1
    return dict(labelled_episodes=labelled, precision=_ratio(matches, predicted), recall=_ratio(matches, visible))


def _outcomes(rows, facts, recordings, annotations):
    committed = [(key, t) for key, r in rows.items() for t in r["transitions"]]
    attempts = [(key, t) for key, t in committed if t["kind"] == "new"]
    arrived = [(key, t) for key, t in attempts if t["status"] == "arrived"]
    selected = [a for r in rows.values() for a in r["selected"]]
    retreats = [t for _, t in committed if t["retreat_step"] is not None]
    trajectories = {i: trajectory_transitions(recordings.get(i), facts[i]) for i in rows}
    known = [t for t in trajectories.values() if t and t["ended_on_goal_level"] is not None]
    estimates = [(t["actual_actions"], t["quote"]) for _, t in arrived if t.get("quote")]
    errors = [cost - quote["expected_actions"] for cost, quote in estimates]
    by_phase = {phase: _quantiles(t["actual"][phase] - t["quote"][phase] for _, t in arrived if t.get("quote"))
                for phase in ("approach_actions", "align", "validation", "flight", "exit", "orientation")}
    prefixes = Counter(k for row in rows.values() for k in row["prefixes"])
    realized = [a for row in rows.values() for a in row["attempts"]]
    same = [key for key in rows if facts[key]["same_storey"] is True]
    departed = {key for key, _ in attempts}
    required = [(key, t) for key, t in attempts if facts[key]["direction"] in ("up", "down", "either")]
    correct = sum(facts[key]["direction"] in ("either", "up" if t["direction"] > 0 else "down") for key, t in required)
    result = dict(
        arrival_by_sign={name: _ratio(sum(t["direction"] == sign for _, t in arrived),
                                     sum(t["direction"] == sign for _, t in attempts)) for sign, name in ((1, "up"), (-1, "down"))},
        aborted_approaches=_ratio(sum(a["status"] != "committed" for a in selected), len(selected)),
        recovery=_ratio(sum(t["status"] == "retreated" for t in retreats), len(retreats)),
        timeouts=sum(t["status"] == "unfinished" or t["reason"] in ("budget", "retreat_exhausted") for _, t in committed),
        wrong_level=_ratio(sum(not t["ended_on_goal_level"] for t in known), len(known)),
        direction_correct=_ratio(correct, len(required)),
        same_floor_departure_proxy=_ratio(sum(key in departed for key in same), len(same)),
        returns=sum(t["kind"] == "return" for _, t in committed),
        unauthorized_excursions=sum(t["kind"] == "accidental" for _, t in committed),
        reverse_loops=sum(sum(x["direction"] != y["direction"] for x, y in zip(trips, trips[1:]))
                          for trips in ([t for t in r["transitions"] if t["kind"] == "new" and t["status"] == "arrived"]
                                        for r in rows.values())),
        predicted_actions=_quantiles(q["expected_actions"] for _, q in estimates),
        actual_actions=_quantiles(cost for cost, _ in estimates), actual_minus_predicted=_quantiles(errors),
        cost_mae=_mean(abs(e) for e in errors), cost_error_by_phase=by_phase,
        over_upper=_ratio(sum(cost > q["upper_actions"] for cost, q in estimates), len(estimates)),
        remaining_on_landing=_quantiles(t["remaining_on_landing"] for _, t in arrived),
        chosen_prefixes=dict(sorted(prefixes.items())), executed_opportunities=len(realized),
        predicted_m2=_quantiles(a["predicted_m2"] for a in realized), realized_m2=_quantiles(a["inspected_m2"] for a in realized),
        gain_error_m2=_quantiles(a["inspected_m2"] - a["predicted_m2"] for a in realized),
        annotations=annotation_scores(rows, annotations),
        recommendations=dict(sum((r["recommendations"] for r in rows.values()), Counter())))
    for n in (2, 3):
        visits = [(key, trips[n-2]) for key, row in rows.items()
                  for trips in [[t for t in row["transitions"] if t["kind"] == "new" and t["status"] == "arrived"]]
                  if len(trips) >= n-1]
        useful, first_target = [], []
        for key, t in visits:
            visit = t["next_visit"]
            early = (rows[key]["success"] and rows[key]["stop_reason"] == "target_stop"
                     and rows[key]["transitions"][-1] == t)
            useful.append(visit["search_actions"] >= 60 or early)
            if visit["first_target_step"] is not None:
                first_target.append(visit["first_target_step"] - t["settled_step"])
        result["storey_%d" % n] = dict(useful=_ratio(sum(useful), len(visits)),
                                       gain20_m2=_quantiles(t["next_visit"]["gain20_m2"] for _, t in visits),
                                       gain60_m2=_quantiles(t["next_visit"]["gain60_m2"] for _, t in visits),
                                       first_target_actions=_quantiles(first_target))
    missed = defaultdict(list)
    for key, row in rows.items():
        if facts[key]["same_storey"] is not False or row["success"]:
            continue
        if key in departed:
            reason = "arrived_no_success" if any(t["status"] == "arrived" for t in row["transitions"]) else "failed_traversal"
        elif not row["proposals"]:
            reason = "no_proposal"
        elif "budget" in row["vetoes"]:
            reason = "too_late"
        else:
            reason = "rejected"
        missed[reason].append(key)
    result["cross_failures"] = dict(missed)
    return result


def report(arms, *, episodes_dir=DEFAULT_EPISODES_DIR, levels_csv=DEFAULT_LEVELS_CSV,
           storey_m=DEFAULT_STOREY_M, resamples=10000, annotations=None):
    require(type(resamples) is int and resamples > 0 and math.isfinite(storey_m) and storey_m > 0, "invalid report settings")
    require(arms and len({name for name, _ in arms}) == len(arms) and all(name for name, _ in arms), "duplicate or missing arms")
    controls, loaded = {}, {}
    try:
        for name, roots in arms:
            loaded[name] = _load(roots, controls)
    except (KeyError, TypeError, OSError) as exc:
        raise ValueError("incomplete paired manifest: %s" % exc) from exc
    base_name = arms[0][0]
    base = loaded[base_name][0]
    ids = sorted(base)
    for name, (rows, _, _) in loaded.items():
        require(set(rows) == set(ids), "missing or extra episode IDs in " + name)
        require(all((r["scene_id"], r["target_category"]) == (base[k]["scene_id"], base[k]["target_category"])
                    for k, r in rows.items()), "mismatched episode target or scene in " + name)
    for scene in {r["scene_id"] for r in base.values()}:
        filename = scene + ".json.gz"
        require(controls["dataset"].get(filename) == sha256_of(Path(episodes_dir) / "content" / filename),
                "offline label file does not match the paired scene: " + scene)
    facts = storey_facts(ids, episodes_dir, levels_csv, storey_m)
    require(all(base[i]["target_category"] == facts[i]["target_category"] for i in ids), "published target mismatch")
    groups = dict(all=ids, same=[i for i in ids if facts[i]["same_storey"] is True],
                  cross=[i for i in ids if facts[i]["same_storey"] is False],
                  stair_spawn=[i for i in ids if facts[i]["start_kind"] == "stairs"])
    for sign in ("up", "down", "either", "unknown"):
        groups[sign] = [i for i in ids if facts[i]["direction"] == sign]
    for label, field in (("scene", "scene_id"), ("category", "target_category")):
        for value in sorted({row[field] for row in base.values()}):
            groups[label + "/" + value] = [i for i in ids if base[i][field] == value]
    result = dict(arms=list(loaded), episodes=len(ids), resamples=resamples, seed=SEED, storey_m=storey_m,
                  group_sizes={k: len(v) for k, v in groups.items()}, per_arm={}, paired={}, outcomes={},
                  treatments={}, errors={}, controls_digest=digest(controls))
    for name, (rows, recordings, treatment) in loaded.items():
        result["treatments"][name] = treatment
        result["per_arm"][name] = {group: _group(rows, members) for group, members in groups.items()}
        result["errors"][name] = [i for i in ids if rows[i]["agent_error"] is not None]
        if name != base_name:
            result["paired"][name] = {key: paired(base, rows, members, resamples) for key, members in groups.items()}
        result["outcomes"][name] = _outcomes(rows, facts, recordings, annotations or {})
    return result


def _number(value, scale=1.):
    return "n/a" if value is None else "%.3f" % (value * scale)


def render(data):
    lines = ["Paired MP3D: %d episodes, %d bootstrap resamples, seed %d." %
             (data["episodes"], data["resamples"], data["seed"]),
             "Shadow choices are recommendations only. Same-storey departure is a proxy, not a causal label.", "",
             "| Arm / stratum | n | SR % | SPL % | SoftSPL % | DTG m | actions | seconds | errors | limit / verified / budget / safety | dSR pts [95%] | dSPL pts [95%] | McNemar p | wins / losses |",
             "|" + "---|" * 14]
    for group in data["group_sizes"]:
        for name in data["arms"]:
            row = data["per_arm"][name][group]
            cells = [name + " / " + group, str(row["n"])] + [_number(row[k], 100.) for k in ("sr", "spl", "soft_spl")]
            cells.extend((_number(row["dtg_m"]), _number(row["steps"]), _number(row["wall_s"]["mean"]), str(row["errors"]),
                          " / ".join(str(row[k]) for k in ("limits", "verified_stops", "budget_stops", "safety_halts"))))
            pair = data["paired"].get(name, {}).get(group)
            if pair:
                cells.extend("%+.2f [%.2f, %.2f]" % (pair[k + "_points"], *pair[k + "_ci"]) for k in ("sr", "spl"))
                cells.extend(("%.5g" % pair["mcnemar_p"], "%d / %d" % (len(pair["wins"]), len(pair["losses"]))))
            else:
                cells.extend(["n/a"] * 4)
            lines.append("| " + " | ".join(cells) + " |")
    for name in data["arms"]:
        lines.extend(("", "## " + name, "", "Treatment: " + json.dumps(data["treatments"][name]),
                      "Agent errors: " + (", ".join(data["errors"][name]) or "none")))
        if name in data["paired"]:
            for key in ("wins", "losses", "early_departure_losses"):
                lines.append(key + ": " + (", ".join(data["paired"][name]["all"][key]) or "none"))
        for key, value in data["outcomes"][name].items():
            lines.append("- %s: %s" % (key, json.dumps(value, allow_nan=False, sort_keys=True).replace("null", "n/a")))
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", help="name=root[,root...]; first arm is the baseline")
    parser.add_argument("--episodes-dir", type=Path, default=DEFAULT_EPISODES_DIR)
    parser.add_argument("--levels-csv", type=Path, default=DEFAULT_LEVELS_CSV)
    parser.add_argument("--storey-m", type=float, default=DEFAULT_STOREY_M)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--stair-annotations", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    data = report(parse_arms(args.arms), episodes_dir=args.episodes_dir,
                  levels_csv=None if str(args.levels_csv) == "none" else args.levels_csv,
                  storey_m=args.storey_m, resamples=args.resamples,
                  annotations=_read(args.stair_annotations) if args.stair_annotations else None)
    text = render(data)
    if args.markdown:
        write_atomically(args.markdown, text)
    if args.json:
        write_atomically(args.json, json.dumps(data, indent=2, allow_nan=False))
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
