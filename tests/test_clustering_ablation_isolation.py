"""Automated isolation, determinism, and infrastructure tests for the 7-block frontier clustering ablation.

Covers:
1. Unified registry registration (`baseline` + 7 candidate blocks = 8 variants), runtime safety
   on synthetic and recorded BEV occupancy maps (zero NaN/shape/bounds/overlap errors), and
   pairwise distinctness across all 28 variant pairs.
2. Strict config and runtime hook isolation verifying `--clustering-block <name>` mutates ONLY
   the frontier clustering module while keeping perception, depth filtering, raw frontier
   extraction, VLM config/prompts, RPT* planner, Hybrid A* controller, STOP criteria, max steps,
   and RNG seeds identical across all 8 variants.
3. Exact determinism of clustering kernels and multi-step `RPTSearchPolicy` episodes, plus
   verification of the 500-episode MP3D manifest, dynamic RTX 4090 hardware scaling, atomic
   crash-resumable JSONL checkpointing, and paired McNemar / bootstrap analysis reporting.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.ndimage import binary_dilation

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for extra_path in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if extra_path not in sys.path:
        sys.path.insert(0, extra_path)

from sparx_agency.core.planning.environment import OccupancyGrid2D, OccupancyGrid2DParams, OccupancyValues
from sparx_agency.core.planning.exploration.frontier_partitions import (
    CANDIDATE_BLOCKS,
    CLUSTERING_BLOCKS,
    CLUSTERING_REGISTRY,
    LOCAL,
    PARTITIONS,
    PUBLISHED,
    get_clustering_block,
    list_clustering_blocks,
    partition_cells,
)
from sparx_agency.core.planning.exploration.frontier_ranking import accessible_frontiers
from sparx_agency.core.planning.exploration.room_costs import frontier_mask
from sparx_agency.core.planning.object_search.frontier_views.tests.rig import Plan
from sparx_agency.core.planning.object_search.frontier_views.tests.test_live_search import VisualModel
from sparx_agency.core.planning.object_search.tests.fixtures import FakeDetector, frame, make_policy
from sparx_agency.core.planning.objnav.labels.datasets.hm3d import hm3d_label_mapper
from sparx_agency.core.planning.objnav.labels.datasets.mp3d import mp3d_label_mapper
from sparx_agency.tasks.planning.objnav_benchmark_runtime.ground_truth.hm3d_categories import HM3D_TABLE
from sparx_agency.tasks.planning.objnav_benchmark_runtime.ground_truth.mp3d_categories import MP3D_TABLE
from sparx_agency.tasks.planning.objnav_benchmark_runtime.ground_truth.source import GroundTruthSource
from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.entrypoint import method_defaults
from sparx_agency.tasks.planning.objnav_benchmark_runtime.hm3d.protocol import HM3D_V1
from sparx_agency.tasks.planning.objnav_benchmark_runtime.hm3d.run import parser as hm3d_parser
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import MP3D_V1
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.run import parser as mp3d_parser
from sparx_agency.tasks.planning.objnav_benchmark_runtime.policy_factory import build_policy, detector_vocabulary

analyzer = importlib.import_module("analyze_clustering_ablation")
manifest_builder = importlib.import_module("build_mp3d_ablation_manifest")
ablation_runner = importlib.import_module("run_clustering_ablation")

RECORDED_HOSPITAL_NPZ = (
    REPO_ROOT / "sparx_agency" / "core" / "mapping" / "topology" / "tests" / "fixtures" / "live_bev_hospital.npz"
)
EXPECTED_ALL_8 = (
    "baseline",
    "vlfm_contour",
    "apexnav_pca",
    "cognav_cc",
    "strive_dbscan",
    "opening_visit",
    "opening_view",
    "body_visit",
)
_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def _canonical_groups(name, frontier, free, unknown, resolution=0.10):
    groups = list(partition_cells(name, frontier, free, unknown, resolution))
    return tuple(sorted(
        tuple(sorted(zip(np.asarray(r, dtype=int).tolist(), np.asarray(c, dtype=int).tolist())))
        for r, c in groups
    ))


def _load_recorded_hospital_map():
    """Load the committed real recorded BEV hospital occupancy grid."""
    assert RECORDED_HOSPITAL_NPZ.is_file(), f"Missing recorded map fixture: {RECORDED_HOSPITAL_NPZ}"
    data = np.load(RECORDED_HOSPITAL_NPZ, allow_pickle=True)
    grid = np.asarray(data["grid"], dtype=np.int8)
    params = OccupancyGrid2DParams(
        resolution=float(data["res"]),
        origin_x=float(data["ox"]),
        origin_y=float(data["oy"]),
    )
    values = OccupancyValues(free=0, occupied=100, unknown=-1)
    world = OccupancyGrid2D(grid, params, values=values)
    frontier, free, unknown = frontier_mask(world, np.ones(grid.shape, dtype=bool))
    return world, frontier, free, unknown


def _synthetic_benchmark_maps():
    """Construct diverse synthetic occupancy maps exercising every distinguishing property of the 8 blocks."""
    maps = []

    # Map A: long 6 m straight opening + 4-cell speck + 2-cell metric gap (0.20 m) + wrapped unknown block.
    g1 = np.full((90, 120), 2, dtype=np.int8)  # 2=unknown, 0=free, 1=occupied
    g1[15:75, 10:75] = 0
    g1[15:75, 75:77] = 1
    g1[15:75, 75:77] = 2        # 6.0 m straight opening along east edge
    g1[30:45, 30:45] = 2        # interior unknown block wrapped on all 4 sides (side split vs CC vs contour)
    g1[60:64, 15:25] = 1        # wall
    g1[59, 15:19] = 0           # 4-cell boundary run (baseline >=4 vs cognav >=5)
    g1[68, 40:43] = 0
    g1[68, 44:47] = 0           # 0.2 m gap bridged by strive_dbscan & opening_*
    free1, unk1 = g1 == 0, g1 == 2
    maps.append(("synthetic_composite", free1 & binary_dilation(unk1, structure=_CROSS), free1, unk1, 0.10))

    # Map B: opposing flanks across a 2.4 m unknown shadow (distinguishes body_visit vs opening_visit).
    g2 = np.full((70, 90), 2, dtype=np.int8)
    g2[10:60, 10:80] = 0
    g2[10:60, 80:82] = 1
    g2[10:12, 10:80] = 1
    g2[58:60, 10:80] = 1
    g2[10:60, 10:12] = 1
    g2[23:47, 30:79] = 2        # 2.4 m wide unknown bay with opposing north & south flanks
    free2, unk2 = g2 == 0, g2 == 2
    maps.append(("synthetic_shadow_flanks", free2 & binary_dilation(unk2, structure=_CROSS), free2, unk2, 0.10))

    # Map C: thin one-pixel floor isthmus & cyclic contour seam (distinguishes vlfm_contour vs cognav_cc).
    grid_chars = np.array([list(r) for r in (
        "....??....",
        "??#..?.#??",
        ".?#.#.?#..",
        "...#?....?",
        "??#..#?...",
        "....??....",
    )])
    free3, unk3 = grid_chars == ".", grid_chars == "?"
    maps.append(("synthetic_thin_isthmus", free3 & binary_dilation(unk3, structure=_CROSS), free3, unk3, 0.10))

    # Map D: 4-cell and 5-cell isolated stretches + 0.45 m gap (distinguishes opening_visit vs strive_dbscan).
    g4 = np.full((40, 80), 2, dtype=np.int8)
    g4[10:25, 10:70] = 0
    g4[24, 15:20] = 0
    g4[25:35, 10:70] = 1
    g4[25, 15:19] = 2           # 4-cell frontier
    g4[25, 30:35] = 2           # 5-cell frontier
    g4[25, 45:48] = 2           # 3-cell frontier
    g4[25, 51:54] = 2           # 3-cell frontier 0.4 m away (within opening JOIN_M=0.6, outside strive eps=0.3)
    free4, unk4 = g4 == 0, g4 == 2
    maps.append(("synthetic_gaps_and_floors", free4 & binary_dilation(unk4, structure=_CROSS), free4, unk4, 0.10))

    return maps


# ---------------------------------------------------------------------------
# 1. Registration, Runtime Safety, and Distinctness across all 8 variants
# ---------------------------------------------------------------------------
def test_registry_contains_baseline_and_all_7_candidate_blocks():
    assert PARTITIONS == EXPECTED_ALL_8
    assert CLUSTERING_BLOCKS == EXPECTED_ALL_8
    assert list_clustering_blocks() == EXPECTED_ALL_8
    assert len(PUBLISHED) == 4
    assert len(LOCAL) == 3
    assert len(CANDIDATE_BLOCKS) == 7
    assert tuple(CLUSTERING_REGISTRY.keys()) == EXPECTED_ALL_8
    for name in EXPECTED_ALL_8:
        fn = get_clustering_block(name)
        assert callable(fn)
    with pytest.raises(ValueError, match="unknown frontier partition"):
        get_clustering_block("nonexistent_clustering_block")


@pytest.mark.parametrize("name", EXPECTED_ALL_8)
def test_all_8_variants_run_safely_on_synthetic_and_recorded_maps(name):
    # Synthetic maps + empty map
    for label, frontier, free, unknown, res in _synthetic_benchmark_maps():
        groups = list(partition_cells(name, frontier, free, unknown, res))
        seen = np.zeros(frontier.shape, dtype=np.int32)
        for rows, cols in groups:
            r = np.asarray(rows)
            c = np.asarray(cols)
            assert r.ndim == 1 and c.ndim == 1 and r.size == c.size and r.size > 0, (name, label)
            assert np.issubdtype(r.dtype, np.integer) and np.issubdtype(c.dtype, np.integer)
            assert (r >= 0).all() and (r < frontier.shape[0]).all()
            assert (c >= 0).all() and (c < frontier.shape[1]).all()
            assert frontier[r, c].all(), f"{name} returned non-frontier cell on {label}"
            np.add.at(seen, (r, c), 1)
        assert seen.max() <= 1, f"{name} emitted overlapping cells on {label}"

    # Empty mask safety
    empty = np.zeros((16, 20), dtype=bool)
    assert list(partition_cells(name, empty, empty, ~empty, 0.10)) == []

    # Recorded real BEV hospital map (413 x 200 @ 0.15 m)
    world, frontier, free, unknown = _load_recorded_hospital_map()
    assert frontier.any()
    rec_groups = list(partition_cells(name, frontier, free, unknown, world.resolution))
    assert len(rec_groups) > 0, f"{name} produced zero clusters on recorded hospital map"
    seen_rec = np.zeros(frontier.shape, dtype=np.int32)
    for rows, cols in rec_groups:
        r = np.asarray(rows)
        c = np.asarray(cols)
        assert r.size == c.size > 0
        assert frontier[r, c].all()
        np.add.at(seen_rec, (r, c), 1)
    assert seen_rec.max() <= 1

    # End-to-end accessible_frontiers on the recorded hospital map: finite goals/geodesics/utilities (no NaN)
    free_ys, free_xs = np.nonzero(free)
    mid = len(free_xs) // 2
    origin_xy = world.grid_to_world(int(free_xs[mid]), int(free_ys[mid]))
    cost = np.where(free, 1.0, np.inf)
    inv = accessible_frontiers(world, cost, None, origin_xy, 0.0, partition=name)
    assert len(inv.goals) == len(inv.clusters) > 0
    for goal, cluster in zip(inv.goals, inv.clusters):
        assert np.isfinite(goal.xy).all()
        assert np.isfinite(goal.geodesic_m) and goal.geodesic_m >= 0.0
        assert np.isfinite(goal.utility) and goal.utility >= 0.0
        assert cluster.size == cluster.rows.size == cluster.cols.size == goal.size_cells


def test_all_8_variants_produce_genuinely_distinct_cluster_outputs():
    maps = _synthetic_benchmark_maps()
    world, rec_f, rec_free, rec_unk = _load_recorded_hospital_map()
    maps.append(("recorded_hospital", rec_f, rec_free, rec_unk, world.resolution))

    signatures = {}
    for name in EXPECTED_ALL_8:
        signatures[name] = tuple(
            _canonical_groups(name, f, fr, un, res) for _, f, fr, un, res in maps
        )

    for i, a in enumerate(EXPECTED_ALL_8):
        for b in EXPECTED_ALL_8[i + 1:]:
            assert signatures[a] != signatures[b], f"Variants {a!r} and {b!r} produced identical partitions on all maps"


# ---------------------------------------------------------------------------
# 2. Strict Isolation Verification (Config Inspection & Runtime Hook Checks)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("benchmark", ["mp3d", "hm3d"])
def test_cli_clustering_block_flag_mutates_only_frontier_clustering(benchmark, monkeypatch):
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.services import llm as llm_service

    class _StubVLM:
        def __init__(self, client):
            self.client = client

        def health(self):
            return {"model": "qwen2.5vl:7b", "digest": "sha256:isolation-test"}

    monkeypatch.setattr(llm_service, "VerifiedLLMClient", _StubVLM)

    if benchmark == "mp3d":
        cli_parser = mp3d_parser()
        mapper = mp3d_label_mapper()
        table = MP3D_TABLE
        protocol = MP3D_V1
    else:
        cli_parser = hm3d_parser()
        mapper = hm3d_label_mapper()
        table = HM3D_TABLE
        protocol = HM3D_V1

    defaults = method_defaults(protocol)
    base_argv = ["--agent", "rpt", "--explorer", "frontier", "--perception", "ground-truth", "--seed", "17"]

    # Omitted flag must match explicit `--clustering-block baseline` identically.
    def _build(extra_argv):
        parsed = cli_parser.parse_args(base_argv + extra_argv)
        src = GroundTruthSource(mapper, table, vocabulary=detector_vocabulary("rpt", mapper))
        return build_policy(parsed, mapper, defaults=defaults, ground_truth=src)

    pol_default, cfg_default = _build([])
    pol_baseline, cfg_baseline = _build(["--clustering-block", "baseline"])
    assert pol_default.settings.frontier_lifecycle.partition == "baseline"
    assert pol_baseline.settings.frontier_lifecycle.partition == "baseline"
    assert cfg_default == cfg_baseline
    cfg_default_json = json.loads(json.dumps(cfg_default))

    # Every candidate block must match `cfg_default` bit-for-bit once ONLY `partition` is popped.
    for name in EXPECTED_ALL_8:
        pol, cfg = _build(["--clustering-block", name])
        assert pol.settings.frontier_lifecycle.partition == name
        assert pol.settings.seed == pol_default.settings.seed == 17
        assert pol.planner_params == pol_default.planner_params
        assert pol.converter_params == pol_default.converter_params
        assert pol.settings.target_closing == pol_default.settings.target_closing
        assert pol.settings.kinematic == pol_default.settings.kinematic

        stripped = json.loads(json.dumps(cfg))
        for owner in (stripped["frontier_search"]["lifecycle"], stripped["adaptation"]["frontier_lifecycle"]):
            if name == "baseline":
                assert "partition" not in owner
            else:
                assert owner.pop("partition") == name
        assert stripped == cfg_default_json, f"Non-clustering config mutated when selecting {name!r} on {benchmark}"


def test_cli_clustering_block_rejects_conflicts_and_invalid_agents(tmp_path):
    mapper = mp3d_label_mapper()
    defaults = method_defaults(MP3D_V1)
    src = GroundTruthSource(mapper, MP3D_TABLE, vocabulary=detector_vocabulary("rpt", mapper))

    # Conflicting --policy-config vs --clustering-block must raise ValueError.
    conflict_cfg = tmp_path / "conflict.json"
    conflict_cfg.write_text(json.dumps({"frontier_lifecycle": {"partition": "vlfm_contour"}}))
    parsed_conflict = mp3d_parser().parse_args([
        "--agent", "rpt", "--perception", "ground-truth",
        "--policy-config", str(conflict_cfg),
        "--clustering-block", "opening_visit",
    ])
    with pytest.raises(ValueError, match="disagrees with --policy-config"):
        build_policy(parsed_conflict, mapper, defaults=defaults, ground_truth=src)

    # Non-rpt agent with --clustering-block must raise ValueError.
    parsed_wrong_agent = mp3d_parser().parse_args([
        "--agent", "falcon-yolo", "--perception", "ground-truth",
        "--clustering-block", "opening_visit",
    ])
    with pytest.raises(ValueError, match="only supported by --agent rpt"):
        build_policy(parsed_wrong_agent, mapper, defaults=defaults, ground_truth=src)


def test_runtime_hook_verifies_identical_upstream_frontier_inputs_and_exclusive_block_dispatch(monkeypatch):
    """Hook CLUSTERING_REGISTRY directly and verify identical inputs & exclusive invocation per variant."""
    plan = Plan().wall(-1.1, -2.1, 5.1, 2.1).free(-1.0, -2.0, 5.0, 2.0).unknown(3.0, -0.2, 5.2, 0.1)
    captured_inputs = {}

    for target_name in EXPECTED_ALL_8:
        call_log = []
        wrapped_registry = {}
        for block_name, orig_fn in CLUSTERING_REGISTRY.items():
            def _make_spy(b_name, fn):
                def _spy(frontier, free, unknown, resolution, **kwargs):
                    call_log.append((b_name, frontier.copy(), free.copy(), unknown.copy(), float(resolution)))
                    return fn(frontier, free, unknown, resolution, **kwargs)
                return _spy
            wrapped_registry[block_name] = _make_spy(block_name, orig_fn)

        monkeypatch.setattr(
            "sparx_agency.core.planning.exploration.frontier_partitions.CLUSTERING_REGISTRY",
            wrapped_registry,
        )
        world = plan.world()
        model = VisualModel([0.5] * 16)
        policy, ep = make_policy(FakeDetector("bed"), model, frontier_lifecycle={"partition": target_name})
        orig_update = policy.mapping.update

        def _mapped(observation, _orig=orig_update, _w=world, **kwargs):
            _orig(observation, **kwargs)
            return _w

        monkeypatch.setattr(policy.mapping, "update", _mapped)
        policy.plan(frame(ep, 0, depth=np.nan))

        # Exclusively the selected block must have been invoked.
        assert len(call_log) >= 1
        assert {entry[0] for entry in call_log} == {target_name}
        _, f_mask, free_mask, unk_mask, res = call_log[0]
        captured_inputs[target_name] = (f_mask, free_mask, unk_mask, res)

        # Telemetry must record positive clustering_ms & cluster counts cleanly.
        diag = policy.frontiers.diagnostics()
        assert diag["cluster_refreshes"] >= 1
        assert diag["cluster_count_mean"] >= 1.0
        assert diag["clustering_ms_mean"] >= 0.0
        assert len(policy.telemetry.latencies["frontier_clustering"]) >= 1

    # Upstream inputs entering the clustering block must be bit-for-bit identical across all 8 variants!
    ref_f, ref_free, ref_unk, ref_res = captured_inputs["baseline"]
    for name in EXPECTED_ALL_8[1:]:
        f_m, fr_m, un_m, res = captured_inputs[name]
        assert res == ref_res
        assert np.array_equal(f_m, ref_f), f"Raw frontier mask differed before clustering for {name}"
        assert np.array_equal(fr_m, ref_free), f"Free mask differed before clustering for {name}"
        assert np.array_equal(un_m, ref_unk), f"Unknown mask differed before clustering for {name}"


# ---------------------------------------------------------------------------
# 3. Determinism (Kernels + Live Policy) & Ablation Infrastructure Checks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", EXPECTED_ALL_8)
def test_clustering_blocks_are_strictly_deterministic(name):
    maps = _synthetic_benchmark_maps()
    world, rec_f, rec_free, rec_unk = _load_recorded_hospital_map()
    maps.append(("recorded_hospital", rec_f, rec_free, rec_unk, world.resolution))

    for label, frontier, free, unknown, res in maps:
        run1 = [
            (np.asarray(r, dtype=int).tolist(), np.asarray(c, dtype=int).tolist())
            for r, c in partition_cells(name, frontier, free, unknown, res)
        ]
        run2 = [
            (np.asarray(r, dtype=int).tolist(), np.asarray(c, dtype=int).tolist())
            for r, c in partition_cells(name, frontier, free, unknown, res)
        ]
        assert run1 == run2, f"Non-deterministic output for {name} on {label}"


@pytest.mark.parametrize("name", EXPECTED_ALL_8)
def test_live_policy_execution_is_deterministic_with_fixed_seed(name, monkeypatch):
    def _run_two_steps():
        world = Plan().wall(-1.1, -2.1, 5.0, 2.1).free(-1.0, -2.0, 5.0, 2.0).world()
        model = VisualModel([0.4, 0.7, 0.2, 0.6] * 4)
        policy, ep = make_policy(FakeDetector("bed"), model, seed=17, frontier_lifecycle={"partition": name})
        orig_update = policy.mapping.update

        def _mapped(observation, _orig=orig_update, _w=world, **kwargs):
            _orig(observation, **kwargs)
            return _w

        monkeypatch.setattr(policy.mapping, "update", _mapped)
        cmds = [policy.plan(frame(ep, step, depth=np.nan)) for step in range(2)]
        node_sig = sorted(
            (nid, n.cell, n.size_cells, n.rows.tolist(), n.cols.tolist())
            for nid, n in policy.frontiers.nodes.items()
        )
        cmd_sig = [(c.waypoints, c.stop, c.final_yaw, c.camera_pitch, c.actions) for c in cmds]
        return cmd_sig, node_sig, policy.frontiers.calls

    first = _run_two_steps()
    second = _run_two_steps()
    assert first == second, f"Live policy non-deterministic for {name}"


def test_mp3d_manifest_is_deterministic_stratified_and_pinned():
    records = manifest_builder.load_mp3d_episodes_from_tracked_csv()
    m1 = manifest_builder.sample_stratified_episodes(records, count=500, seed=manifest_builder.DEFAULT_SEED)
    m2 = manifest_builder.sample_stratified_episodes(records, count=500, seed=manifest_builder.DEFAULT_SEED)
    assert m1 == m2
    assert m1["manifest_sha256"] == manifest_builder.PINNED_MP3D_V1_VAL_500_SHA256
    manifest_builder.validate_manifest(m1, expected_count=500, expected_scenes=manifest_builder.MP3D_V1_VAL_SCENES)
    counts = list(m1["scene_counts"].values())
    assert len(counts) == 11 and min(counts) == 45 and max(counts) == 46
    assert m1["category_count"] == 21


def test_dynamic_hardware_scaling_targets_rtx_4090_without_hardcoding_laptop_specs():
    # RTX 4090 (24 GiB VRAM, ~12 GiB free after Qwen2.5-VL-7B + YOLO) / 64 GiB RAM / 24-thread i9
    hw_4090 = ablation_runner.HardwareSnapshot(
        gpu_name="NVIDIA GeForce RTX 4090",
        vram_total_mib=24576,
        vram_used_mib=12000,
        vram_free_mib=12576,
        ram_total_mib=65536,
        ram_used_mib=10240,
        ram_available_mib=55296,
        cpu_cores=24,
    )
    plan_4090 = ablation_runner.compute_optimal_workers(hw_4090, worker_vram_mib=1350, worker_ram_mib=4800)
    assert 4 <= plan_4090["workers"] <= 8
    assert plan_4090["vram_headroom_mib"] >= 3072
    assert plan_4090["ram_headroom_mib"] >= 3072

    # Constrained 8 GiB VRAM laptop scales safely down to 1 worker without OOMing
    hw_laptop = ablation_runner.HardwareSnapshot(
        gpu_name="RTX Laptop 8GB",
        vram_total_mib=8192,
        vram_used_mib=6500,
        vram_free_mib=1692,
        ram_total_mib=16384,
        ram_used_mib=9000,
        ram_available_mib=7384,
        cpu_cores=8,
    )
    plan_laptop = ablation_runner.compute_optimal_workers(hw_laptop, worker_vram_mib=1350, worker_ram_mib=4800)
    assert plan_laptop["workers"] == 1


def test_atomic_checkpoint_crash_resume_and_statistical_analyzer(tmp_path):
    records = manifest_builder.load_mp3d_episodes_from_tracked_csv()
    manifest = manifest_builder.sample_stratified_episodes(records, count=500, seed=manifest_builder.DEFAULT_SEED)
    out_dir = tmp_path / "ablation_dry"
    rc = ablation_runner.run_dry_run(
        manifest=manifest,
        output_dir=out_dir,
        variants=EXPECTED_ALL_8,
        seed=17,
        resume=False,
    )
    assert rc == 0
    report = (out_dir / "FINAL_COMPARISON_REPORT.md").read_text(encoding="utf-8")
    summary = json.loads((out_dir / "comparison_summary.json").read_text(encoding="utf-8"))
    assert summary["complete"] is True
    assert summary["lock_audit"]["shared_config_consistent"] is True
    for name in EXPECTED_ALL_8:
        assert summary["variants"][name]["episodes"] == 500
        assert f"`{name}`" in report
    assert "McNemar p" in report
    assert "Δ SPL 95% CI" in report
    assert "Engineering Verdict" in report

    # Verify exact McNemar & bootstrap math edge cases
    assert analyzer.exact_mcnemar_pvalue(0, 0) == 1.0
    assert analyzer.exact_mcnemar_pvalue(10, 10) == 1.0
    assert analyzer.exact_mcnemar_pvalue(20, 2) < 0.001
    lo, hi = analyzer.paired_bootstrap_ci([0.1, 0.2, 0.15, 0.25, 0.18], n_boot=2000, seed=42)
    assert 0.0 < lo <= hi < 0.3

    # Verify AtomicEpisodeLog refuses resuming a real run over dry-run JSONL & repairs torn trailing lines
    valid_pairs = {(e["scene_id"], e["episode_id"]) for e in manifest["episodes"]}
    with pytest.raises(ValueError, match="Refusing to resume a real run over dry-run records"):
        ablation_runner.AtomicEpisodeLog(out_dir / "baseline" / "episodes.jsonl", valid_pairs=valid_pairs, allow_dry_run=False)

    torn_path = tmp_path / "torn_episodes.jsonl"
    first_ep = manifest["episodes"][0]
    row = {"scene_id": first_ep["scene_id"], "episode_id": first_ep["episode_id"], "success": True, "dry_run": False}
    torn_path.write_text(json.dumps(row) + "\n{\"scene_id\": \"TRUNCATED", encoding="utf-8")
    ckpt = ablation_runner.AtomicEpisodeLog(torn_path, valid_pairs=valid_pairs, allow_dry_run=False)
    assert len(ckpt.completed) == 1
    assert (first_ep["scene_id"], first_ep["episode_id"]) in ckpt.completed





