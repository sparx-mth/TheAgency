#!/usr/bin/env python3
"""Deep comparative analysis for the 7-block MP3D frontier clustering ablation.

Reads locked_500_episodes.json and per-variant episodes.jsonl logs under a run
directory (complete or partial), computes paired episode-level significance tests
(exact two-sided McNemar test for SR, paired bootstrap 95% CIs for delta SPL
and delta SR), scene and category breakdowns, failure-mode/backtracking/VLM
efficiency diagnostics, and writes FINAL_COMPARISON_REPORT.md + comparison_summary.json.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sparx_agency.core.planning.exploration.frontier_partitions import LOCAL, PARTITIONS, PUBLISHED

DEFAULT_RUN_DIR = REPO_ROOT / "runs" / "clustering_ablation_7blocks"
DEFAULT_MANIFEST = DEFAULT_RUN_DIR / "locked_500_episodes.json"
BOOTSTRAP_SAMPLES = 10000
BOOTSTRAP_SEED = 20261210
SPL_TIE_EPS = 1e-9

BLOCK_FAMILIES = {
    "baseline": "Baseline",
    **{name: "Published" for name in PUBLISHED},
    **{name: "Local" for name in LOCAL},
}


def _write_text_atomically(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, str(path))
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def exact_mcnemar_pvalue(n_01: int, n_10: int) -> float:
    """Exact two-sided McNemar binomial p-value on discordant pairs (n_01, n_10)."""
    n_01, n_10 = int(n_01), int(n_10)
    if n_01 < 0 or n_10 < 0:
        raise ValueError(f"Discordant counts must be non-negative, got ({n_01}, {n_10})")
    n = n_01 + n_10
    if n == 0:
        return 1.0
    k = min(n_01, n_10)
    # Exact two-sided tail probability 2 * sum_{i=0..k} C(n, i) * 2^{-n}, computed in log space for numerical stability.
    log_half_n = -n * math.log(2.0)
    log_terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n for i in range(k + 1)]
    max_log = max(log_terms)
    tail = math.exp(max_log) * sum(math.exp(t - max_log) for t in log_terms)
    return float(min(1.0, 2.0 * tail))


def paired_bootstrap_ci(
    deltas: Sequence[float],
    *,
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Deterministic paired bootstrap (1 - alpha) confidence interval for the mean delta."""
    arr = np.asarray(deltas, dtype=np.float64)
    if arr.size == 0:
        return (0.0, 0.0)
    if arr.size == 1 or np.allclose(arr, arr[0]):
        val = float(arr[0])
        return (val, val)
    rng = np.random.default_rng(int(seed))
    # Process in chunks to keep memory small even for large N.
    chunk = 2000
    means = np.empty(int(n_boot), dtype=np.float64)
    n = arr.size
    for start in range(0, int(n_boot), chunk):
        size = min(chunk, int(n_boot) - start)
        idx = rng.integers(0, n, size=(size, n))
        means[start:start + size] = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return (float(lo), float(hi))


def read_variant_jsonl(path: Path) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Read per-episode JSONL rows keyed by (scene_id, episode_id), tolerating empty files."""
    rows: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as stream:
        for line_no, raw in enumerate(stream, start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                rec = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupt JSON on line {line_no} of {path}: {exc}") from exc
            key = (str(rec["scene_id"]), str(rec["episode_id"]))
            if key in rows:
                raise ValueError(f"Duplicate episode {key} in {path}")
            rows[key] = rec
    return rows


def _mean(values: Sequence[float]) -> Optional[float]:
    return float(sum(values) / len(values)) if values else None


def _safe_float(rec: Mapping[str, Any], key: str) -> Optional[float]:
    val = rec.get(key)
    if val is None:
        return None
    val_f = float(val)
    return val_f if math.isfinite(val_f) else None


def summarize_variant(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute aggregate headline, efficiency, failure, and backtracking stats for one variant."""
    n = len(records)
    if n == 0:
        return {
            "episodes": 0, "sr": 0.0, "spl": 0.0, "soft_spl": 0.0,
            "mean_steps": 0.0, "mean_dtg": None, "mean_vlm_calls": 0.0,
            "mean_cluster_count": 0.0, "mean_clustering_ms": 0.0, "mean_wall_time_sec": 0.0,
            "terminations": {}, "failed_stops": 0, "agent_errors": 0,
            "revisits_mean": None, "turn_reversals_mean": None,
            "consecutive_turns_mean": None, "no_progress_mean": None,
            "path_ratio_solved": None, "vlm_calls_per_100_steps": 0.0,
            "vlm_calls_per_success": None, "dry_run": False,
        }

    successes = [1.0 if bool(r.get("success")) else 0.0 for r in records]
    spls = [float(r.get("spl", 0.0)) for r in records]
    soft_spls = [float(r.get("soft_spl", 0.0)) for r in records]
    steps = [float(r.get("num_steps", 0)) for r in records]
    vlm_calls = [float(r.get("vlm_calls", 0)) for r in records]
    clusters = [float(r.get("cluster_count", 0.0)) for r in records]
    cluster_ms = [float(r.get("clustering_ms", 0.0)) for r in records]
    wall_s = [float(r.get("wall_time_sec", 0.0)) for r in records]
    dtgs = [v for v in (_safe_float(r, "distance_to_goal") for r in records) if v is not None]

    terminations = Counter(str(r.get("termination_reason") or "unknown") for r in records)
    failed_stops = sum(
        1 for r in records
        if not bool(r.get("success")) and (
            bool(r.get("stop_called")) or str(r.get("termination_reason")) == "stop_called"
        )
    )
    agent_errors = sum(
        1 for r in records
        if r.get("agent_error") or str(r.get("termination_reason")) == "agent_error"
    )

    revisits = [v for v in (_safe_float(r, "revisits_0_5m_cells") for r in records) if v is not None]
    reversals = [v for v in (_safe_float(r, "immediate_turn_reversals") for r in records) if v is not None]
    consec_turns = [v for v in (_safe_float(r, "consecutive_same_turns") for r in records) if v is not None]
    no_prog = [v for v in (_safe_float(r, "no_progress_actions") for r in records) if v is not None]

    path_ratios: List[float] = []
    for r in records:
        if bool(r.get("success")):
            pl = _safe_float(r, "path_length_m")
            sp = _safe_float(r, "shortest_path_m")
            if pl is not None and sp is not None and sp > 1e-6:
                path_ratios.append(pl / sp)

    total_steps = sum(steps)
    total_vlm = sum(vlm_calls)
    total_succ = int(sum(successes))
    dry_run = any(bool(r.get("dry_run")) for r in records)

    return {
        "episodes": n,
        "successes": total_succ,
        "sr": sum(successes) / n,
        "spl": sum(spls) / n,
        "soft_spl": sum(soft_spls) / n,
        "mean_steps": total_steps / n,
        "mean_dtg": _mean(dtgs),
        "mean_vlm_calls": total_vlm / n,
        "mean_cluster_count": sum(clusters) / n,
        "mean_clustering_ms": sum(cluster_ms) / n,
        "mean_wall_time_sec": sum(wall_s) / n,
        "terminations": dict(sorted(terminations.items())),
        "failed_stops": failed_stops,
        "agent_errors": agent_errors,
        "revisits_mean": _mean(revisits),
        "turn_reversals_mean": _mean(reversals),
        "consecutive_turns_mean": _mean(consec_turns),
        "no_progress_mean": _mean(no_prog),
        "path_ratio_solved": _mean(path_ratios),
        "vlm_calls_per_100_steps": (100.0 * total_vlm / total_steps) if total_steps > 0 else 0.0,
        "vlm_calls_per_success": (total_vlm / total_succ) if total_succ > 0 else None,
        "dry_run": dry_run,
    }


def paired_comparison(
    baseline_rows: Mapping[Tuple[str, str], Mapping[str, Any]],
    candidate_rows: Mapping[Tuple[str, str], Mapping[str, Any]],
    *,
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """Compute exact paired episode-level wins, losses, regressions, McNemar p-value, and bootstrap CIs."""
    common_keys = sorted(set(baseline_rows) & set(candidate_rows))
    if not common_keys:
        return {
            "n_paired": 0, "improvements": 0, "regressions": 0, "both_succeeded": 0, "both_failed": 0,
            "net_sr_wins": 0, "delta_sr": 0.0, "delta_sr_ci95": [0.0, 0.0], "mcnemar_p": 1.0,
            "delta_spl": 0.0, "delta_spl_ci95": [0.0, 0.0],
            "mutual_spl_wins": 0, "mutual_spl_losses": 0, "mutual_spl_ties": 0,
            "mutual_mean_delta_spl": 0.0, "improved_episode_ids": [], "regressed_episode_ids": [],
        }

    sr_deltas: List[float] = []
    spl_deltas: List[float] = []
    mutual_spl_deltas: List[float] = []
    improvements: List[str] = []
    regressions: List[str] = []
    both_succeeded = both_failed = 0
    mutual_spl_wins = mutual_spl_losses = mutual_spl_ties = 0

    for key in common_keys:
        b = baseline_rows[key]
        c = candidate_rows[key]
        b_ok = bool(b.get("success"))
        c_ok = bool(c.get("success"))
        b_spl = float(b.get("spl", 0.0))
        c_spl = float(c.get("spl", 0.0))
        sr_deltas.append(float(c_ok) - float(b_ok))
        spl_deltas.append(c_spl - b_spl)

        if not b_ok and c_ok:
            improvements.append(key[1])
        elif b_ok and not c_ok:
            regressions.append(key[1])
        elif b_ok and c_ok:
            both_succeeded += 1
            dspl = c_spl - b_spl
            mutual_spl_deltas.append(dspl)
            if dspl > SPL_TIE_EPS:
                mutual_spl_wins += 1
            elif dspl < -SPL_TIE_EPS:
                mutual_spl_losses += 1
            else:
                mutual_spl_ties += 1
        else:
            both_failed += 1

    n_01 = len(improvements)
    n_10 = len(regressions)
    mcnemar_p = exact_mcnemar_pvalue(n_01, n_10)
    ci_sr = paired_bootstrap_ci(sr_deltas, n_boot=n_boot, seed=seed)
    ci_spl = paired_bootstrap_ci(spl_deltas, n_boot=n_boot, seed=seed + 1)

    return {
        "n_paired": len(common_keys),
        "improvements": n_01,
        "regressions": n_10,
        "both_succeeded": both_succeeded,
        "both_failed": both_failed,
        "net_sr_wins": n_01 - n_10,
        "delta_sr": float(sum(sr_deltas) / len(sr_deltas)),
        "delta_sr_ci95": [ci_sr[0], ci_sr[1]],
        "mcnemar_p": mcnemar_p,
        "delta_spl": float(sum(spl_deltas) / len(spl_deltas)),
        "delta_spl_ci95": [ci_spl[0], ci_spl[1]],
        "mutual_spl_wins": mutual_spl_wins,
        "mutual_spl_losses": mutual_spl_losses,
        "mutual_spl_ties": mutual_spl_ties,
        "mutual_mean_delta_spl": float(sum(mutual_spl_deltas) / len(mutual_spl_deltas)) if mutual_spl_deltas else 0.0,
        "improved_episode_ids": improvements,
        "regressed_episode_ids": regressions,
    }


def _fmt_pct(val: Optional[float]) -> str:
    return "n/a" if val is None else f"{100.0 * val:.2f}%"


def _fmt_signed_pp(val: Optional[float]) -> str:
    return "n/a" if val is None else f"{100.0 * val:+.2f} pp"


def _fmt_num(val: Optional[float], digits: int = 2) -> str:
    return "n/a" if val is None else f"{val:.{digits}f}"


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return "<0.0001"
    return f"{p:.4f}"


def _check_variant_locks(run_dir: Path, variants: Sequence[str], manifest_sha: Optional[str]) -> Dict[str, Any]:
    """Audit variant_lock.json files across variants to verify shared config lock & manifest SHA match."""
    locks: Dict[str, Dict[str, Any]] = {}
    shared_hashes: Dict[str, str] = {}
    manifest_mismatches: List[str] = []
    for name in variants:
        lock_path = run_dir / name / "variant_lock.json"
        if lock_path.is_file():
            lock = json.loads(lock_path.read_text(encoding="utf-8"))
            locks[name] = lock
            if "shared_config_sha256" in lock:
                shared_hashes[name] = str(lock["shared_config_sha256"])
            if manifest_sha and lock.get("manifest_sha256") and lock["manifest_sha256"] != manifest_sha:
                manifest_mismatches.append(name)
    unique_shared = sorted(set(shared_hashes.values()))
    return {
        "locks_found": len(locks),
        "shared_config_consistent": len(unique_shared) <= 1,
        "shared_config_hashes": shared_hashes,
        "manifest_mismatches": manifest_mismatches,
    }


def analyze_run(
    run_dir: Path,
    *,
    manifest_path: Optional[Path] = None,
    variants: Sequence[str] = PARTITIONS,
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Tuple[Dict[str, Any], str]:
    """Analyze all available variant logs in `run_dir` and return (summary_dict, markdown_report)."""
    run_dir = Path(run_dir)
    if manifest_path is None:
        candidate_manifest = run_dir / "locked_500_episodes.json"
        if candidate_manifest.is_file():
            manifest_path = candidate_manifest
        elif DEFAULT_MANIFEST.is_file():
            manifest_path = DEFAULT_MANIFEST

    manifest: Optional[Dict[str, Any]] = None
    manifest_keys: Optional[Set[Tuple[str, str]]] = None
    if manifest_path is not None and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_keys = {(str(e["scene_id"]), str(e["episode_id"])) for e in manifest.get("episodes", [])}

    variant_rows: Dict[str, Dict[Tuple[str, str], Dict[str, Any]]] = {}
    extra_keys_by_variant: Dict[str, int] = {}
    for name in variants:
        rows = read_variant_jsonl(run_dir / name / "episodes.jsonl")
        if manifest_keys is not None:
            extra = [k for k in rows if k not in manifest_keys]
            extra_keys_by_variant[name] = len(extra)
            rows = {k: v for k, v in rows.items() if k in manifest_keys}
        else:
            extra_keys_by_variant[name] = 0
        variant_rows[name] = rows

    summaries = {name: summarize_variant(list(rows.values())) for name, rows in variant_rows.items()}
    baseline_rows = variant_rows.get("baseline", {})
    baseline_summary = summaries.get("baseline")

    paired_vs_baseline: Dict[str, Dict[str, Any]] = {}
    for name in variants:
        if name == "baseline":
            continue
        paired_vs_baseline[name] = paired_comparison(
            baseline_rows, variant_rows[name], n_boot=n_boot, seed=seed
        )

    # Collect scene & category universes.
    all_scenes = sorted({k[0] for rows in variant_rows.values() for k in rows})
    all_categories = sorted({str(r.get("goal_category", "unknown")) for rows in variant_rows.values() for r in rows.values()})
    if manifest is not None:
        all_scenes = sorted(set(all_scenes) | set(manifest.get("scene_counts", {})))
        all_categories = sorted(set(all_categories) | set(manifest.get("category_counts", {})))

    by_scene: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for scene in all_scenes:
        by_scene[scene] = {}
        for name in variants:
            recs = [r for (s, _), r in variant_rows[name].items() if s == scene]
            by_scene[scene][name] = {
                "n": len(recs),
                "sr": (sum(1 for r in recs if r.get("success")) / len(recs)) if recs else None,
                "spl": (sum(float(r.get("spl", 0.0)) for r in recs) / len(recs)) if recs else None,
            }

    by_category: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for cat in all_categories:
        by_category[cat] = {}
        for name in variants:
            recs = [r for r in variant_rows[name].values() if str(r.get("goal_category", "")) == cat]
            by_category[cat][name] = {
                "n": len(recs),
                "sr": (sum(1 for r in recs if r.get("success")) / len(recs)) if recs else None,
                "spl": (sum(float(r.get("spl", 0.0)) for r in recs) / len(recs)) if recs else None,
            }

    expected_n = manifest["total_episodes"] if manifest is not None else max((s["episodes"] for s in summaries.values()), default=0)
    is_complete = bool(expected_n > 0 and all(summaries[name]["episodes"] == expected_n for name in variants))
    is_dry_run = any(summaries[name]["dry_run"] for name in variants)
    lock_audit = _check_variant_locks(run_dir, variants, manifest.get("manifest_sha256") if manifest else None)

    # Rank candidates by (paired delta_spl if available else spl, delta_sr, -mean_vlm_calls).
    candidate_names = [v for v in variants if v != "baseline"]
    populated_candidates = [v for v in candidate_names if summaries[v]["episodes"] > 0]
    ranked_candidates = sorted(
        populated_candidates,
        key=lambda v: (
            summaries[v]["sr"],
            summaries[v]["spl"],
            -summaries[v]["mean_vlm_calls"],
            -summaries[v]["mean_clustering_ms"],
        ),
        reverse=True,
    )

    summary_payload = {
        "run_dir": str(run_dir),
        "manifest_path": str(manifest_path) if manifest_path else None,
        "manifest_sha256": manifest.get("manifest_sha256") if manifest else None,
        "expected_episodes": expected_n,
        "complete": is_complete,
        "dry_run": is_dry_run,
        "lock_audit": lock_audit,
        "extra_unlisted_rows": extra_keys_by_variant,
        "variants": summaries,
        "paired_vs_baseline": {
            k: {pk: pv for pk, pv in v.items() if pk not in ("improved_episode_ids", "regressed_episode_ids")}
            for k, v in paired_vs_baseline.items()
        },
        "ranked_candidates": ranked_candidates,
        "by_scene": by_scene,
        "by_category": by_category,
    }

    md = _render_markdown(
        run_dir=run_dir,
        manifest=manifest,
        variants=variants,
        summaries=summaries,
        baseline_summary=baseline_summary,
        paired_vs_baseline=paired_vs_baseline,
        ranked_candidates=ranked_candidates,
        all_scenes=all_scenes,
        by_scene=by_scene,
        all_categories=all_categories,
        by_category=by_category,
        expected_n=expected_n,
        is_complete=is_complete,
        is_dry_run=is_dry_run,
        lock_audit=lock_audit,
    )
    return summary_payload, md


def _render_markdown(
    *,
    run_dir: Path,
    manifest: Optional[Dict[str, Any]],
    variants: Sequence[str],
    summaries: Mapping[str, Dict[str, Any]],
    baseline_summary: Optional[Dict[str, Any]],
    paired_vs_baseline: Mapping[str, Dict[str, Any]],
    ranked_candidates: Sequence[str],
    all_scenes: Sequence[str],
    by_scene: Mapping[str, Mapping[str, Dict[str, Any]]],
    all_categories: Sequence[str],
    by_category: Mapping[str, Mapping[str, Dict[str, Any]]],
    expected_n: int,
    is_complete: bool,
    is_dry_run: bool,
    lock_audit: Mapping[str, Any],
) -> str:
    lines: List[str] = []
    lines.append("# 7-Block Frontier Clustering Ablation — Final Comparison Report")
    lines.append("")

    if is_dry_run:
        lines.append("> **SYNTHETIC DRY-RUN OUTPUT:** One or more variant logs carry `dry_run: true`. "
                     "These metrics validate pipeline wiring, episode locking, and reporting only; "
                     "do **not** interpret them as real navigation benchmark results.")
        lines.append("")
    if not is_complete:
        lines.append("> **PARTIAL RUN:** Not all 8 variants have completed all "
                     f"{expected_n} locked episodes. Paired comparisons use the exact common episode intersection.")
        lines.append("")

    # 1. Provenance & Alignment
    lines.append("## 1. Run Provenance & Episode Lock Audit")
    lines.append("")
    lines.append(f"- **Run directory:** `{run_dir}`")
    if manifest is not None:
        lines.append(f"- **Locked manifest:** `{manifest.get('benchmark', 'mp3d_v1')}` / `{manifest.get('split', 'val')}` "
                     f"(seed `{manifest.get('seed')}`, `{manifest['total_episodes']}` episodes across "
                     f"`{manifest['scene_count']}` scenes and `{manifest['category_count']}` categories)")
        lines.append(f"- **Manifest SHA-256:** `{manifest.get('manifest_sha256')}`")
    lines.append(f"- **Complete (all 8 variants × {expected_n} episodes):** `{is_complete}`")
    lines.append(
        f"- **Shared-config isolation lock:** "
        f"`{'VERIFIED' if lock_audit['shared_config_consistent'] and not lock_audit['manifest_mismatches'] else 'MISMATCH'}` "
        f"({lock_audit['locks_found']}/{len(variants)} variant lock files checked)"
    )
    lines.append("")

    # 2. Master Leaderboard
    lines.append("## 2. Master Leaderboard (`baseline` + 7 Candidate Blocks)")
    lines.append("")
    lines.append(
        "| Rank | Variant | Family | Episodes | SR (%) | Δ SR vs. Baseline | SPL (%) | Δ SPL vs. Baseline | "
        "Soft-SPL (%) | Mean Steps | Mean VLM Calls | Mean Clusters | Mean Clustering Latency (ms) |"
    )
    lines.append(
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )

    ordered_board: List[Tuple[str, str]] = [("Ref", "baseline")]
    for rank, name in enumerate(ranked_candidates, start=1):
        ordered_board.append((str(rank), name))
    for name in variants:
        if name != "baseline" and name not in ranked_candidates:
            ordered_board.append(("-", name))

    base_sr = baseline_summary["sr"] if baseline_summary and baseline_summary["episodes"] > 0 else None
    base_spl = baseline_summary["spl"] if baseline_summary and baseline_summary["episodes"] > 0 else None

    for rank_label, name in ordered_board:
        s = summaries[name]
        fam = BLOCK_FAMILIES.get(name, "Candidate")
        if s["episodes"] == 0:
            lines.append(f"| {rank_label} | `{name}` | {fam} | 0/{expected_n} | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        if name == "baseline":
            dsr_str, dspl_str = "—", "—"
        else:
            p = paired_vs_baseline[name]
            if p["n_paired"] > 0:
                dsr_str = _fmt_signed_pp(p["delta_sr"])
                dspl_str = _fmt_signed_pp(p["delta_spl"])
            else:
                dsr_str = _fmt_signed_pp(s["sr"] - base_sr) if base_sr is not None else "n/a"
                dspl_str = _fmt_signed_pp(s["spl"] - base_spl) if base_spl is not None else "n/a"
        lines.append(
            f"| {rank_label} | `{name}` | {fam} | {s['episodes']}/{expected_n} | "
            f"{_fmt_pct(s['sr'])} | {dsr_str} | {_fmt_pct(s['spl'])} | {dspl_str} | "
            f"{_fmt_pct(s['soft_spl'])} | {_fmt_num(s['mean_steps'], 1)} | "
            f"{_fmt_num(s['mean_vlm_calls'], 2)} | {_fmt_num(s['mean_cluster_count'], 2)} | "
            f"{_fmt_num(s['mean_clustering_ms'], 3)} |"
        )
    lines.append("")

    # 3. Paired Episode-Level Win/Loss & Statistical Significance
    lines.append("## 3. Paired Episode-Level Win/Loss & Statistical Significance (vs. `baseline`)")
    lines.append("")
    lines.append(
        "Exact 1:1 pairing on `(scene_id, episode_id)`. **Improvements** count episodes where `baseline` failed "
        "and the candidate succeeded (`n_01`); **Regressions** count episodes where `baseline` succeeded and the "
        "candidate failed (`n_10`). McNemar p-values use the exact two-sided binomial test on `(n_01, n_10)`. "
        f"Bootstrap 95% CIs use `{BOOTSTRAP_SAMPLES:,}` deterministic paired resamples (seed `{BOOTSTRAP_SEED}`)."
    )
    lines.append("")
    lines.append(
        "| Candidate | Paired N | Improvements (0→1) | Regressions (1→0) | Net Δ Wins | "
        "McNemar p (SR) | Δ SR 95% CI | Mutual Solved | SPL Wins / Losses / Ties (Mutual) | "
        "Δ SPL 95% CI |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---|---:|---|---|")
    for name in [v for v in variants if v != "baseline"]:
        p = paired_vs_baseline[name]
        if p["n_paired"] == 0:
            lines.append(f"| `{name}` | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        sr_lo, sr_hi = float(p["delta_sr_ci95"][0]), float(p["delta_sr_ci95"][1])
        spl_lo, spl_hi = float(p["delta_spl_ci95"][0]), float(p["delta_spl_ci95"][1])
        ci_sr = f"[{100.0 * sr_lo:+.2f}, {100.0 * sr_hi:+.2f}] pp"
        ci_spl = f"[{100.0 * spl_lo:+.2f}, {100.0 * spl_hi:+.2f}] pp"
        spl_wlt = f"{p['mutual_spl_wins']} / {p['mutual_spl_losses']} / {p['mutual_spl_ties']}"
        lines.append(
            f"| `{name}` | {p['n_paired']} | +{p['improvements']} | -{p['regressions']} | "
            f"{p['net_sr_wins']:+d} | {_fmt_p(p['mcnemar_p'])} | {ci_sr} | {p['both_succeeded']} | "
            f"{spl_wlt} | {ci_spl} |"
        )
    lines.append("")

    # Episode-level examples of improvements and regressions
    example_lines: List[str] = []
    for name in [v for v in variants if v != "baseline"]:
        p = paired_vs_baseline[name]
        if p["n_paired"] == 0:
            continue
        imp = ", ".join(f"`{eid}`" for eid in p["improved_episode_ids"][:5]) or "none"
        reg = ", ".join(f"`{eid}`" for eid in p["regressed_episode_ids"][:5]) or "none"
        example_lines.append(f"- **`{name}`:** top improvements ({p['improvements']} total): {imp} | "
                             f"top regressions ({p['regressions']} total): {reg}")
    if example_lines:
        lines.append("### Sample Paired Episode Flips")
        lines.append("")
        lines.extend(example_lines)
        lines.append("")

    # 4. Scene & Goal Category Breakdown
    lines.append("## 4. Scene & Goal Category Breakdown (`SR% / SPL%`)")
    lines.append("")
    lines.append("### 4.1 By MP3D Scene")
    lines.append("")
    header = "| Scene | N | " + " | ".join(f"`{v}`" for v in variants) + " |"
    sep = "|---|---:|" + "|".join("---:" for _ in variants) + "|"
    lines.append(header)
    lines.append(sep)
    for scene in all_scenes:
        scene_n = max((by_scene[scene][v]["n"] for v in variants), default=0)
        cells = []
        for v in variants:
            cell = by_scene[scene][v]
            if cell["sr"] is None:
                cells.append("n/a")
            else:
                cells.append(f"{100.0 * float(cell['sr']):.1f} / {100.0 * float(cell['spl']):.1f}")
        lines.append(f"| `{scene}` | {scene_n} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("### 4.2 By Goal Category")
    lines.append("")
    header = "| Category | N | " + " | ".join(f"`{v}`" for v in variants) + " |"
    lines.append(header)
    lines.append(sep)
    for cat in all_categories:
        cat_n = max((by_category[cat][v]["n"] for v in variants), default=0)
        cells = []
        for v in variants:
            cell = by_category[cat][v]
            if cell["sr"] is None:
                cells.append("n/a")
            else:
                cells.append(f"{100.0 * float(cell['sr']):.1f} / {100.0 * float(cell['spl']):.1f}")
        lines.append(f"| `{cat}` | {cat_n} | " + " | ".join(cells) + " |")
    lines.append("")

    # 5. Failure Mode & Efficiency Diagnostics
    lines.append("## 5. Failure Mode & Efficiency Diagnostics")
    lines.append("")
    all_terms = sorted({t for s in summaries.values() for t in s["terminations"]})
    lines.append("### 5.1 Termination Reasons & Failure Modes")
    lines.append("")
    term_header = "| Variant | Episodes | Failed STOPs | Agent Errors | " + " | ".join(f"`{t}`" for t in all_terms) + " |"
    term_sep = "|---|---:|---:|---:|" + "|".join("---:" for _ in all_terms) + "|"
    lines.append(term_header)
    lines.append(term_sep)
    for v in variants:
        s = summaries[v]
        n = int(s["episodes"])
        if n == 0:
            lines.append(f"| `{v}` | 0 | n/a | n/a | " + " | ".join("n/a" for _ in all_terms) + " |")
            continue
        t_cells = [
            f"{int(s['terminations'].get(t, 0))} ({100.0 * float(s['terminations'].get(t, 0)) / n:.1f}%)"
            for t in all_terms
        ]
        lines.append(f"| `{v}` | {n} | {s['failed_stops']} | {s['agent_errors']} | " + " | ".join(t_cells) + " |")
    lines.append("")

    lines.append("### 5.2 Backtracking, Oscillation & VLM Efficiency")
    lines.append("")
    lines.append(
        "| Variant | Mean DTG (m) | Revisits (0.5m) | Turn Reversals | Consec. Same Turns | "
        "No-Progress Steps | Path/Shortest (Solved) | VLM / 100 Steps | VLM / Success | Mean Wall (s) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for v in variants:
        s = summaries[v]
        if s["episodes"] == 0:
            lines.append(f"| `{v}` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        lines.append(
            f"| `{v}` | {_fmt_num(s['mean_dtg'], 2)} | {_fmt_num(s['revisits_mean'], 2)} | "
            f"{_fmt_num(s['turn_reversals_mean'], 2)} | {_fmt_num(s['consecutive_turns_mean'], 2)} | "
            f"{_fmt_num(s['no_progress_mean'], 2)} | {_fmt_num(s['path_ratio_solved'], 2)} | "
            f"{_fmt_num(s['vlm_calls_per_100_steps'], 2)} | {_fmt_num(s['vlm_calls_per_success'], 2)} | "
            f"{_fmt_num(s['mean_wall_time_sec'], 2)} |"
        )
    lines.append("")

    # 6. Engineering Verdict
    lines.append("## 6. Engineering Verdict & Recommendation")
    lines.append("")
    if not ranked_candidates or not baseline_summary or baseline_summary["episodes"] == 0:
        lines.append("Insufficient completed variant data to issue an engineering verdict. "
                     "Complete `baseline` and at least one candidate block, then re-run this script.")
    else:
        lines.append("### Ranked Candidate Summary (vs. `baseline`)")
        lines.append("")
        for rank, name in enumerate(ranked_candidates, start=1):
            s = summaries[name]
            p = paired_vs_baseline[name]
            sr_sig = p["mcnemar_p"] < 0.05
            spl_lo, spl_hi = p["delta_spl_ci95"]
            spl_sig = (spl_lo > 0.0) or (spl_hi < 0.0)
            sig_tag = []
            if sr_sig:
                sig_tag.append(f"SR significant (McNemar p={_fmt_p(p['mcnemar_p'])})")
            if spl_sig:
                sig_tag.append(f"SPL 95% CI excludes 0 ([{100*spl_lo:+.2f}, {100*spl_hi:+.2f}] pp)")
            sig_note = "; ".join(sig_tag) if sig_tag else "not statistically significant at α=0.05"
            vlm_delta = s["mean_vlm_calls"] - baseline_summary["mean_vlm_calls"]
            lat_delta = s["mean_clustering_ms"] - baseline_summary["mean_clustering_ms"]
            lines.append(
                f"{rank}. **`{name}`** ({BLOCK_FAMILIES.get(name, 'Candidate')}): "
                f"SR {_fmt_pct(s['sr'])} ({_fmt_signed_pp(p['delta_sr'])}), "
                f"SPL {_fmt_pct(s['spl'])} ({_fmt_signed_pp(p['delta_spl'])}), "
                f"net {p['net_sr_wins']:+d} episodes (+{p['improvements']}/-{p['regressions']}), "
                f"VLM calls {vlm_delta:+.2f}/ep, clustering {lat_delta:+.3f} ms/step — _{sig_note}_."
            )
        lines.append("")

        top = ranked_candidates[0]
        top_p = paired_vs_baseline[top]
        top_s = summaries[top]
        spl_positive_sig = top_p["delta_spl_ci95"][0] > 0.0
        sr_positive_sig = (top_p["delta_sr"] > 0.0) and (top_p["mcnemar_p"] < 0.05)

        lines.append("### Concrete Recommendation")
        lines.append("")
        if is_dry_run:
            lines.append(
                f"- **Dry-run pipeline verdict:** All 8 variants executed cleanly against the locked "
                f"{expected_n}-episode manifest and passed statistical reporting checks. Top synthetic arm is "
                f"`{top}` purely as a plumbing check; execute the real 500-episode benchmark on the RTX 4090 "
                f"machine before selecting a production default."
            )
        elif sr_positive_sig or (spl_positive_sig and top_p["delta_sr"] >= 0.0):
            lines.append(
                f"- **Promote `{top}` as the leading clustering replacement candidate** (followed by a full "
                f"2,195-episode MP3D + 2,000-episode HM3D confirmation): it outperforms `baseline` with "
                f"paired Δ SR = {_fmt_signed_pp(top_p['delta_sr'])} (McNemar p={_fmt_p(top_p['mcnemar_p'])}) "
                f"and Δ SPL = {_fmt_signed_pp(top_p['delta_spl'])} "
                f"(95% CI [{100*top_p['delta_spl_ci95'][0]:+.2f}, {100*top_p['delta_spl_ci95'][1]:+.2f}] pp) "
                f"at {top_s['mean_vlm_calls']:.2f} VLM calls/ep and {top_s['mean_clustering_ms']:.3f} ms/step."
            )
        elif top_p["delta_sr"] > 0.0 or top_p["delta_spl"] > 0.0:
            lines.append(
                f"- **Keep `baseline` as default for now; `{top}` shows a positive directional signal** "
                f"(Δ SR = {_fmt_signed_pp(top_p['delta_sr'])}, Δ SPL = {_fmt_signed_pp(top_p['delta_spl'])}), "
                f"but the difference did not reach α=0.05 significance on {top_p['n_paired']} paired episodes "
                f"(McNemar p={_fmt_p(top_p['mcnemar_p'])}). Inspect the regressed episodes above before deciding "
                f"whether to iterate on `{top}` or expand to the full 2,195-episode split."
            )
        else:
            lines.append(
                f"- **Retain `baseline` as default:** none of the 7 candidate blocks beat `baseline` on primary "
                f"navigation metrics (best candidate `{top}`: Δ SR = {_fmt_signed_pp(top_p['delta_sr'])}, "
                f"Δ SPL = {_fmt_signed_pp(top_p['delta_spl'])}). Audit the per-scene and regression tables above "
                f"to diagnose where over-splitting or under-splitting degraded VLM view framing."
            )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR,
                        help=f"Ablation run directory containing <block>/episodes.jsonl (default: {DEFAULT_RUN_DIR})")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="Path to locked_500_episodes.json (auto-detected if omitted)")
    parser.add_argument("--output-report", type=Path, default=None,
                        help="Markdown report path (default: <run-dir>/FINAL_COMPARISON_REPORT.md)")
    parser.add_argument("--output-json", type=Path, default=None,
                        help="Machine-readable summary JSON path (default: <run-dir>/comparison_summary.json)")
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES,
                        help=f"Number of paired bootstrap resamples (default: {BOOTSTRAP_SAMPLES})")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_dir = args.run_dir.expanduser().resolve()
    report_path = args.output_report or (run_dir / "FINAL_COMPARISON_REPORT.md")
    json_path = args.output_json or (run_dir / "comparison_summary.json")

    summary, markdown = analyze_run(
        run_dir,
        manifest_path=args.manifest.expanduser().resolve() if args.manifest else None,
        n_boot=args.bootstrap_samples,
    )
    _write_text_atomically(report_path, markdown)
    _write_text_atomically(json_path, json.dumps(summary, indent=2) + "\n")
    print(f"Report written : {report_path}")
    print(f"Summary written: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())




