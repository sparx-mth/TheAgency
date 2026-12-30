#!/usr/bin/env python3
"""Build and validate the deterministic 500-episode MP3D ablation manifest.

Samples 500 episodes from the published MP3D ObjectNav v1 validation split
(2,195 episodes across 11 scenes and 21 goal categories) using a fixed random
seed, stratified evenly across all available MP3D scenes and balanced across
target object categories.

No machine-specific paths are embedded in the canonical episode list or hash,
so running this script on any machine with MP3D v1 val produces the exact same
episode selection and SHA-256 digest.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_SEED = 20261210
DEFAULT_COUNT = 500
DEFAULT_SPLIT = "val"
DEFAULT_VERSION = "v1"
DEFAULT_OUTPUT = REPO_ROOT / "runs" / "clustering_ablation_7blocks" / "locked_500_episodes.json"
TRACKED_MP3D_VAL_CSV = (
    REPO_ROOT / "sparx_agency" / "tasks" / "planning" / "objnav_benchmark_runtime" / "mp3d" / "sets" / "mp3d_val_levels.csv"
)
#: Canonical SHA-256 of the 500-episode MP3D v1 val manifest generated with DEFAULT_SEED=20261210.
PINNED_MP3D_V1_VAL_500_SHA256 = "e93e007b372fb786bcae15a2417f3779b629ac920f4974900e301fc359cbe574"

#: Official 11 MP3D ObjectNav v1 validation scene hashes.
MP3D_V1_VAL_SCENES = (
    "2azQ1b91cZZ",
    "8194nk5LbLH",
    "EU6Fwq7SyZv",
    "QUCTc6BB5sX",
    "TbHJrupSAjP",
    "X7HyMhZNoso",
    "Z6MFQCViBuw",
    "oLBMNvg9in8",
    "pLe4wQe7qrG",
    "x8F5xyUWy9e",
    "zsNo4HB9uLZ",
)


def compute_episode_ids_sha256(episode_ids: Sequence[str]) -> str:
    """Compute canonical SHA-256 digest over the ordered episode IDs."""
    payload = ("\n".join(str(eid) for eid in episode_ids) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def discover_mp3d_episodes_dir(explicit: Optional[Path] = None, *, split: str = DEFAULT_SPLIT,
                               version: str = DEFAULT_VERSION) -> Path:
    """Locate the MP3D ObjectNav episodes directory across standard workstation layouts."""
    candidates: List[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit).expanduser())
    env_dir = os.environ.get("MP3D_EPISODES_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    data_root = os.environ.get("DATA")
    if data_root:
        candidates.append(Path(data_root).expanduser() / "objectnav" / "mp3d" / version / split)
    candidates.append(Path.home() / "datasets" / "objectnav" / "mp3d" / version / split)
    candidates.append(REPO_ROOT / "data" / "datasets" / "objectnav" / "mp3d" / version / split)

    for candidate in candidates:
        resolved = candidate.resolve()
        if (resolved / f"{split}.json.gz").is_file():
            return resolved

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"MP3D {version}/{split} episodes directory not found (expected {split}.json.gz). "
        f"Searched: {searched}. Set --episodes-dir or MP3D_EPISODES_DIR."
    )


def load_mp3d_episodes(episodes_dir: Path, *, split: str = DEFAULT_SPLIT,
                       version: str = DEFAULT_VERSION, full: bool = True) -> List[Dict[str, Any]]:
    """Load MP3D episode metadata directly from compressed JSON shards without needing Habitat."""
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.dataset import MP3DDataset
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import protocol_for

    protocol = protocol_for(version).with_split(split)
    dataset = MP3DDataset(
        episodes_dir,
        None,
        protocol,
        full=full,
        require_scenes=False,
    )
    records: List[Dict[str, Any]] = []
    for episode in dataset.episodes.values():
        records.append({
            "scene_id": episode.scene_key,
            "episode_id": episode.episode_id,
            "source_episode_id": episode.source_episode_id,
            "goal_category": episode.category,
            "published_geodesic_m": (
                None if episode.published_geodesic_m is None else round(float(episode.published_geodesic_m), 6)
            ),
        })
    return records


def _allocate_scene_quotas(scene_sizes: Mapping[str, int], count: int) -> Dict[str, int]:
    """Allocate `count` slots as evenly as possible across all scenes."""
    scenes = sorted(scene_sizes)
    if not scenes:
        raise ValueError("Cannot allocate quotas with zero scenes")
    total_available = sum(int(scene_sizes[s]) for s in scenes)
    if total_available < count:
        raise ValueError(f"Requested {count} episodes, but only {total_available} are available across {len(scenes)} scenes")

    quotas = {scene: 0 for scene in scenes}
    remaining = int(count)
    while remaining > 0:
        eligible = [s for s in scenes if quotas[s] < int(scene_sizes[s])]
        if not eligible:
            break
        share = remaining // len(eligible)
        if share > 0:
            for scene in eligible:
                add = min(share, int(scene_sizes[scene]) - quotas[scene])
                quotas[scene] += add
                remaining -= add
        else:
            # Distribute remainder deterministically to scenes with highest remaining capacity, then scene name.
            eligible.sort(key=lambda s: (-(int(scene_sizes[s]) - quotas[s]), s))
            for scene in eligible[:remaining]:
                quotas[scene] += 1
                remaining -= 1
    if sum(quotas.values()) != count:
        raise ValueError(f"Quota allocation mismatch: got {sum(quotas.values())}, expected {count}")
    return quotas


def sample_stratified_episodes(
    episode_records: Sequence[Mapping[str, Any]],
    *,
    count: int = DEFAULT_COUNT,
    seed: int = DEFAULT_SEED,
    benchmark: str = "mp3d_v1",
    split: str = DEFAULT_SPLIT,
) -> Dict[str, Any]:
    """Deterministically sample `count` episodes stratified evenly by scene and balanced by goal category."""
    if int(count) < 1:
        raise ValueError(f"count must be positive, got {count!r}")
    by_scene_cat: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    scene_sizes: Dict[str, int] = Counter()
    seen_ids: Set[str] = set()

    for raw in episode_records:
        scene_id = str(raw["scene_id"])
        episode_id = str(raw["episode_id"])
        goal_category = str(raw["goal_category"])
        if episode_id in seen_ids:
            raise ValueError(f"Duplicate episode_id in source pool: {episode_id}")
        seen_ids.add(episode_id)
        scene_sizes[scene_id] += 1
        by_scene_cat.setdefault(scene_id, {}).setdefault(goal_category, []).append({
            "scene_id": scene_id,
            "episode_id": episode_id,
            "source_episode_id": str(raw.get("source_episode_id", "")),
            "goal_category": goal_category,
            "published_geodesic_m": raw.get("published_geodesic_m"),
        })

    quotas = _allocate_scene_quotas(scene_sizes, int(count))
    rng = random.Random(int(seed))

    # Canonicalize and deterministically shuffle each (scene, category) queue.
    queues: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for scene_id in sorted(by_scene_cat):
        queues[scene_id] = {}
        for category in sorted(by_scene_cat[scene_id]):
            bucket = sorted(by_scene_cat[scene_id][category], key=lambda item: item["episode_id"])
            rng.shuffle(bucket)
            queues[scene_id][category] = bucket

    selected: List[Dict[str, Any]] = []
    scene_selected: Dict[str, int] = Counter()
    scene_cat_counts: Dict[str, Counter] = {s: Counter() for s in quotas}
    global_cat_counts: Counter = Counter()

    # Round-robin across scenes, prioritizing least-represented categories locally and globally.
    ordered_scenes = sorted(quotas)
    while len(selected) < int(count):
        progressed = False
        for scene_id in ordered_scenes:
            if scene_selected[scene_id] >= quotas[scene_id]:
                continue
            available_cats = [cat for cat, items in queues[scene_id].items() if items]
            if not available_cats:
                raise ValueError(f"Scene {scene_id} exhausted before meeting quota {quotas[scene_id]}")
            chosen_cat = min(
                available_cats,
                key=lambda cat: (scene_cat_counts[scene_id][cat], global_cat_counts[cat], cat),
            )
            item = queues[scene_id][chosen_cat].pop(0)
            selected.append(item)
            scene_selected[scene_id] += 1
            scene_cat_counts[scene_id][chosen_cat] += 1
            global_cat_counts[chosen_cat] += 1
            progressed = True
        if not progressed:
            break

    # Canonical deterministic ordering by (scene_id, episode_id) with explicit 0..N-1 index.
    selected.sort(key=lambda item: (item["scene_id"], item["episode_id"]))
    indexed_episodes = []
    for idx, item in enumerate(selected):
        indexed_episodes.append({
            "index": idx,
            "scene_id": item["scene_id"],
            "episode_id": item["episode_id"],
            "source_episode_id": item["source_episode_id"],
            "goal_category": item["goal_category"],
            "published_geodesic_m": item["published_geodesic_m"],
        })

    episode_ids = [item["episode_id"] for item in indexed_episodes]
    scene_counts = dict(sorted(Counter(item["scene_id"] for item in indexed_episodes).items()))
    category_counts = dict(sorted(Counter(item["goal_category"] for item in indexed_episodes).items()))

    manifest = {
        "schema_version": 1,
        "benchmark": benchmark,
        "split": split,
        "seed": int(seed),
        "sampling_strategy": "stratified_scene_even_category_balanced_round_robin",
        "total_episodes": len(indexed_episodes),
        "scene_count": len(scene_counts),
        "category_count": len(category_counts),
        "manifest_sha256": compute_episode_ids_sha256(episode_ids),
        "scene_counts": scene_counts,
        "category_counts": category_counts,
        "episode_ids": episode_ids,
        "episodes": indexed_episodes,
    }
    return manifest


def validate_manifest(
    manifest: Mapping[str, Any],
    *,
    expected_count: int = DEFAULT_COUNT,
    expected_scenes: Optional[Iterable[str]] = None,
    expected_sha256: Optional[str] = None,
    check_even_stratification: bool = True,
) -> Dict[str, Any]:
    """Validate structural integrity, exact count, scene coverage, and SHA-256 lock of a manifest."""
    if not isinstance(manifest, Mapping):
        raise ValueError("Manifest must be a JSON object")
    episodes = manifest.get("episodes")
    episode_ids = manifest.get("episode_ids")
    if not isinstance(episodes, list) or not isinstance(episode_ids, list):
        raise ValueError("Manifest must contain 'episodes' and 'episode_ids' lists")
    if len(episodes) != int(expected_count) or len(episode_ids) != int(expected_count):
        raise ValueError(
            f"Manifest episode count mismatch: episodes={len(episodes)}, episode_ids={len(episode_ids)}, "
            f"expected={expected_count}"
        )
    if manifest.get("total_episodes") != int(expected_count):
        raise ValueError(
            f"Manifest total_episodes={manifest.get('total_episodes')} != expected {expected_count}"
        )

    extracted_ids: List[str] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    scene_counter: Counter = Counter()
    category_counter: Counter = Counter()

    for idx, entry in enumerate(episodes):
        if not isinstance(entry, Mapping):
            raise ValueError(f"Manifest entry {idx} is not an object")
        scene_id = str(entry.get("scene_id") or "")
        episode_id = str(entry.get("episode_id") or "")
        goal_category = str(entry.get("goal_category") or "")
        if not scene_id or not episode_id or not goal_category:
            raise ValueError(f"Manifest entry {idx} missing scene_id, episode_id, or goal_category")
        if not episode_id.startswith(scene_id + "/"):
            raise ValueError(f"Manifest entry {idx} episode_id {episode_id!r} does not match scene_id {scene_id!r}")
        pair = (scene_id, episode_id)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate (scene_id, episode_id) in manifest: {pair}")
        seen_pairs.add(pair)
        extracted_ids.append(episode_id)
        scene_counter[scene_id] += 1
        category_counter[goal_category] += 1

    if extracted_ids != [str(eid) for eid in episode_ids]:
        raise ValueError("Manifest 'episode_ids' does not align 1:1 with 'episodes'")

    recomputed_sha = compute_episode_ids_sha256(extracted_ids)
    if manifest.get("manifest_sha256") != recomputed_sha:
        raise ValueError(
            f"Manifest SHA-256 mismatch: recorded={manifest.get('manifest_sha256')}, recomputed={recomputed_sha}"
        )
    if expected_sha256 is not None and recomputed_sha != expected_sha256:
        raise ValueError(f"Manifest SHA-256 {recomputed_sha} != required {expected_sha256}")

    if dict(scene_counter) != dict(manifest.get("scene_counts") or {}):
        raise ValueError("Manifest scene_counts does not match episodes")
    if dict(category_counter) != dict(manifest.get("category_counts") or {}):
        raise ValueError("Manifest category_counts does not match episodes")

    if expected_scenes is not None:
        required = set(expected_scenes)
        present = set(scene_counter)
        missing = sorted(required - present)
        if missing:
            raise ValueError(f"Manifest missing required MP3D scenes: {missing}")

    if check_even_stratification and len(scene_counter) > 1:
        counts = list(scene_counter.values())
        if max(counts) - min(counts) > 1:
            raise ValueError(
                f"Manifest scenes are not evenly stratified: min={min(counts)}, max={max(counts)}, "
                f"counts={dict(sorted(scene_counter.items()))}"
            )

    return dict(manifest)


def write_json_atomically(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON atomically via temp file + fsync + os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, str(path))
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_mp3d_episodes_from_tracked_csv(csv_path: Path = TRACKED_MP3D_VAL_CSV) -> List[Dict[str, Any]]:
    """Load the 2,195 MP3D v1 val episode identities from the repo's tracked survey CSV."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Tracked MP3D val CSV not found at {csv_path}")
    records: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            eid = str(row["episode"])
            scene_id = eid.split("/", 1)[0]
            geo_raw = row.get("geodesic_m", "")
            try:
                geo = float(geo_raw)
                geo_val = round(geo, 6) if math.isfinite(geo) else None
            except (TypeError, ValueError):
                geo_val = None
            records.append({
                "scene_id": scene_id,
                "episode_id": eid,
                "source_episode_id": str(int(eid.split("/", 1)[1])),
                "goal_category": str(row["category"]),
                "published_geodesic_m": geo_val,
            })
    return records


def ensure_manifest(
    manifest_path: Path = DEFAULT_OUTPUT,
    *,
    episodes_dir: Optional[Path] = None,
    count: int = DEFAULT_COUNT,
    seed: int = DEFAULT_SEED,
    split: str = DEFAULT_SPLIT,
    version: str = DEFAULT_VERSION,
    allow_partial: bool = False,
    allow_csv_fallback: bool = False,
) -> Dict[str, Any]:
    """Validate an existing manifest or deterministically generate one from the local MP3D dataset."""
    manifest_path = Path(manifest_path)
    expected_scenes = None if allow_partial else MP3D_V1_VAL_SCENES

    if manifest_path.is_file():
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = validate_manifest(
            loaded,
            expected_count=count,
            expected_scenes=expected_scenes,
            check_even_stratification=not allow_partial,
        )
        # If local MP3D dataset is accessible, cross-verify every locked episode exists in it.
        try:
            resolved_dir = discover_mp3d_episodes_dir(episodes_dir, split=split, version=version)
        except FileNotFoundError:
            return manifest
        local_records = load_mp3d_episodes(resolved_dir, split=split, version=version, full=not allow_partial)
        local_ids = {rec["episode_id"] for rec in local_records}
        missing_in_dataset = [eid for eid in manifest["episode_ids"] if eid not in local_ids]
        if missing_in_dataset:
            raise ValueError(
                f"Manifest {manifest_path} contains {len(missing_in_dataset)} episode(s) not present in "
                f"{resolved_dir} (first: {missing_in_dataset[0]}). Regenerate with --force."
            )
        return manifest

    try:
        resolved_dir = discover_mp3d_episodes_dir(episodes_dir, split=split, version=version)
        records = load_mp3d_episodes(resolved_dir, split=split, version=version, full=not allow_partial)
    except FileNotFoundError:
        if not (allow_csv_fallback and split == DEFAULT_SPLIT and version == DEFAULT_VERSION):
            raise
        records = load_mp3d_episodes_from_tracked_csv()

    manifest = sample_stratified_episodes(
        records,
        count=count,
        seed=seed,
        benchmark=f"mp3d_{version}",
        split=split,
    )
    validate_manifest(
        manifest,
        expected_count=count,
        expected_scenes=expected_scenes,
        check_even_stratification=not allow_partial,
    )
    write_json_atomically(manifest_path, manifest)
    return manifest


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes-dir", type=Path, default=None,
                        help="Path to MP3D ObjectNav split dir (holding val.json.gz and content/)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help=f"Output manifest JSON path (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT,
                        help=f"Exact number of locked episodes (default: {DEFAULT_COUNT})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"Deterministic sampling seed (default: {DEFAULT_SEED})")
    parser.add_argument("--split", default=DEFAULT_SPLIT, help="MP3D split name (default: val)")
    parser.add_argument("--version", default=DEFAULT_VERSION, help="MP3D version (default: v1)")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite an existing manifest even if one already exists")
    parser.add_argument("--verify-only", action="store_true",
                        help="Validate an existing manifest without modifying it")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.verify_only:
        if not args.output.is_file():
            raise FileNotFoundError(f"Manifest not found for verification: {args.output}")
        loaded = json.loads(args.output.read_text(encoding="utf-8"))
        manifest = validate_manifest(
            loaded,
            expected_count=args.count,
            expected_scenes=MP3D_V1_VAL_SCENES,
        )
        print(
            f"VALID manifest: {args.output} | episodes={manifest['total_episodes']} "
            f"| scenes={manifest['scene_count']} | categories={manifest['category_count']} "
            f"| sha256={manifest['manifest_sha256'][:16]}"
        )
        return 0

    if args.force and args.output.is_file():
        args.output.unlink()

    manifest = ensure_manifest(
        args.output,
        episodes_dir=args.episodes_dir,
        count=args.count,
        seed=args.seed,
        split=args.split,
        version=args.version,
    )
    print(
        f"Manifest ready: {args.output}\n"
        f"  total_episodes : {manifest['total_episodes']}\n"
        f"  scenes         : {manifest['scene_count']} "
        f"(min={min(manifest['scene_counts'].values())}, max={max(manifest['scene_counts'].values())})\n"
        f"  categories     : {manifest['category_count']} "
        f"(min={min(manifest['category_counts'].values())}, max={max(manifest['category_counts'].values())})\n"
        f"  seed           : {manifest['seed']}\n"
        f"  manifest_sha256: {manifest['manifest_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())





