"""Short-geodesic, disjoint, same-storey MP3D val cohort. Selection geometry is evaluator-only."""
import argparse
from collections import Counter, defaultdict
import csv
import fcntl
from importlib import import_module
import io
import math
from pathlib import Path
import statistics

import numpy as np

from sparx_agency.tasks.planning.objnav_benchmark.results_io import write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.geodesic import view_point_positions
from sparx_agency.tasks.planning.objnav_benchmark_runtime.hm3d.episode_levels import open_pathfinder
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import soft_commitment_hard64 as trial
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import soft_commitment_replication as replication
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.dataset import MP3DDataset
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.hard400_set import sha
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import protocol_for
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.single_storey_set import DEFAULT_LEVELS, qualifies, read_levels


ROOT = trial.REPO/'runs/mp3d_soft_commitment_easy128_qwen3vl8b_ideal_gt'
HARD = replication.ORIGINAL.with_name('mp3d_soft_commitment_hard128_qwen3vl8b_ideal_gt')
N, PER_SCENE, SPAWN_EPS_M = 128, 16, .01
RULE = ('16 shortest eligible agent-navmesh geodesics to the nearest target viewpoint per original house; '
        'ties by episode ID. Navigable floor start outside 0.10 m, goal on the start storey, whole path '
        'within 0.20 m of spawn elevation, agreement with published distance within 1 mm. Exclude '
        'hard-128 and earlier tuning IDs; reject same-house start positions within 1 cm of a hard or '
        'already selected easy start regardless of orientation/category. No policy outcomes used.')


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def hard_targets():
    manifests = [trial.read(p/'experiment.json') for p in (replication.ORIGINAL, HARD/'new64')]
    expected = [(i, s['targets'][i]) for s in manifests for i in s['ids']]
    pairs = [(r['episode_id'], r['target']) for r in read_csv(HARD/'episodes.csv')]
    if expected != pairs or len(pairs) != N or len(dict(pairs)) != N:
        raise ValueError('incomplete or inconsistent prior hard-128 exclusion set')
    return dict(pairs)


def xyz(row):
    pos = tuple(float(row[k]) for k in ('spawn_x', 'spawn_y', 'spawn_z'))
    if not all(map(math.isfinite, pos)):
        raise ValueError('non-finite spawn')
    return pos


def pick(rows, hard_spawns, quota=PER_SCENE):
    """Called per house. Reject coordinate duplicates even under a different goal or orientation."""
    chosen, used = [], list(hard_spawns.values())
    for r in sorted(rows, key=lambda x: (x['geodesic_m'], x['episode_id'])):
        pos = xyz(r)
        if r['episode_id'] in hard_spawns or any(math.dist(pos, other) <= SPAWN_EPS_M for other in used):
            continue
        chosen.append(r)
        used.append(pos)
        if len(chosen) == quota:
            return chosen
    raise ValueError('not enough distinct validated short starts; no padding or relaxed gates')


def geometry(hard, tuning, levels):
    multi_goal_path = import_module('habitat_sim').MultiGoalShortestPath
    protocol = protocol_for('v1')
    data = Path.home()/'datasets'
    scenes = sorted({i.split('/')[0] for i in hard})
    selected, previous, pool_sizes = [], {}, {}
    for scene in scenes:
        ds = MP3DDataset(data/'objectnav/mp3d/v1/val', data/'scene_datasets', protocol, full=False, scenes=[scene])
        prior = {i: ds.episodes[i].start_position for i in hard if i.split('/')[0] == scene}
        if any(ds.episodes[i].category != hard[i] for i in prior):
            raise ValueError('hard target identity mismatch')
        previous.update(prior)
        mesh, _ = ds.scene_assets(ds.episodes[next(iter(prior))])
        sim = open_pathfinder(mesh)
        rows, queries = [], {}
        try:
            for i, ep in sorted(ds.episodes.items()):
                level, pos = levels[i], ep.start_position
                if i in hard or i in tuning or not qualifies(level) or not sim.pathfinder.is_navigable(pos):
                    continue
                if ep.category != level['category'] or ep.published_geodesic_m is None:
                    raise ValueError('invalid native episode: '+i)
                if ep.goals_key not in queries:
                    q = queries[ep.goals_key] = multi_goal_path()
                    q.requested_ends = view_point_positions(ds.goals_for(ep))
                q = queries[ep.goals_key]
                q.requested_start = np.asarray(pos, np.float32)
                if not sim.pathfinder.find_path(q):
                    continue
                d, pts = float(q.geodesic_distance), np.asarray(q.points, dtype=float)
                if not math.isfinite(d) or d <= protocol.success_distance_m or not len(pts):
                    continue
                dz = float(np.max(np.abs(pts[:, 1] - pos[1])))
                if not math.isfinite(dz) or dz > .2 or abs(d-ep.published_geodesic_m) > .001:
                    continue
                rows.append(dict(episode_id=i, scene=scene, target=ep.category, geodesic_m=d,
                                 published_geodesic_m=ep.published_geodesic_m, max_path_dz_m=dz,
                                 spawn_x=pos[0], spawn_y=pos[1], spawn_z=pos[2]))
        finally:
            sim.close()
        pool_sizes[scene] = len(rows)
        selected.extend(pick(rows, prior))
    return sorted(selected, key=lambda r: r['episode_id']), previous, pool_sizes


def audit(rows, previous, hard):
    by_scene = defaultdict(list)
    for i, pos in previous.items():
        by_scene[i.split('/')[0]].append(tuple(pos))
    ids = [r['episode_id'] for r in rows]
    counts = Counter(i.split('/')[0] for i in ids)
    if (set(previous) != set(hard) or len(previous) != N or len(set(ids)) != N or len(ids) != N or
            set(ids) & set(hard) or set(counts) != set(by_scene) or len(counts) != 8 or set(counts.values()) != {PER_SCENE}):
        raise ValueError('duplicate, missing, overlapping or unbalanced IDs')
    seen = defaultdict(list)
    cross = within = math.inf
    for r in rows:
        scene, pos = r['scene'], xyz(r)
        if scene != r['episode_id'].split('/')[0]:
            raise ValueError('scene mismatch')
        cross = min(cross, min(math.dist(pos, q) for q in by_scene[scene]))
        within = min(within, min((math.dist(pos, q) for q in seen[scene]), default=math.inf))
        seen[scene].append(pos)
    if min(cross, within) <= SPAWN_EPS_M:
        raise ValueError('overlapping spawn coordinates')
    ds = [float(r['geodesic_m']) for r in rows]
    return dict(easy=N, prior=len(hard), id_overlap=0, spawn_overlap=0, within_easy_spawn_duplicates=0,
                spawn_tolerance_m=SPAWN_EPS_M, nearest_prior_spawn_m=cross, nearest_other_easy_spawn_m=within,
                per_scene=dict(counts), geodesic_min_m=min(ds), geodesic_median_m=statistics.median(ds), geodesic_max_m=max(ds))


def prepare(root):
    hard = hard_targets()
    ref = trial.read(replication.ORIGINAL/'experiment.json')
    digest = trial.read(replication.ORIGINAL/'admission.json')['model']['digest']
    meta = DEFAULT_LEVELS.with_name('hard400_v1.meta.json')
    if (sha(DEFAULT_LEVELS) != trial.read(meta)['levels_sha256'] or trial.rt.manifest_sha256(trial.TAG) != ref['manifest']):
        raise ValueError('original level survey or model changed')
    fixed = dict(cohort_name='easy-128', episode_count=N, selection_rule=RULE, hard_csv_sha256=sha(HARD/'episodes.csv'),
                 levels_sha256=sha(DEFAULT_LEVELS), seed=17, sources=ref['sources'], revisions=replication.REVISIONS,
                 llm=ref['llm'], manifest=ref['manifest'], served_digest=digest)
    manifest = root/'experiment.json'
    if not manifest.exists():
        if any(p.name != 'study.lock' for p in root.iterdir()):
            raise ValueError('refusing to adopt unowned output')
        rows, previous, sizes = geometry(hard, set(trial.read(meta)['excluded_tuning_ids']),
                                         {r['episode']: r for r in read_levels(DEFAULT_LEVELS)})
        checks = audit(rows, previous, hard)
        text = io.StringIO()
        writer = csv.DictWriter(text, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        write_atomically(root/'selection.csv', text.getvalue())
        trial.save(root/'hard_spawns.json', previous)
        trial.save(root/'overlap.json', checks)
        ids = [r['episode_id'] for r in rows]
        for arm, revision in replication.REVISIONS.items():
            trial.checkout(trial.REPO, root/('src-'+arm), revision)
        trial.save(root/'anchor.json', trial.PROFILE)
        trial.save(manifest, dict(fixed, ids=ids, targets={r['episode_id']: r['target'] for r in rows},
                                  shards=[ids[i:i+4] for i in range(0, N, 4)], eligible_before_spawn_check=sizes,
                                  selection_sha256=sha(root/'selection.csv'), spawns_sha256=sha(root/'hard_spawns.json')))
    spec = trial.read(manifest)
    rows = read_csv(root/'selection.csv')
    ids = [r['episode_id'] for r in rows]
    if (any(spec.get(k) != v for k, v in fixed.items()) or trial.read(root/'anchor.json') != trial.PROFILE or
            sha(root/'selection.csv') != spec['selection_sha256'] or sha(root/'hard_spawns.json') != spec['spawns_sha256'] or
            ids != spec['ids'] or spec['targets'] != {r['episode_id']: r['target'] for r in rows} or
            spec['shards'] != [ids[i:i+4] for i in range(0, N, 4)] or
            audit(rows, trial.read(root/'hard_spawns.json'), hard) != trial.read(root/'overlap.json')):
        raise ValueError('easy-128 selection, settings or overlap evidence changed')
    for arm, revision in replication.REVISIONS.items():
        src = root/('src-'+arm)
        trial.checkout(trial.REPO, src, revision)
        if trial.source_fingerprint(src/'sparx_agency') != ref['sources'][arm]:
            raise ValueError('different frozen policy: '+arm)
    return spec


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args()
    dest = args.root.expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/'study.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = prepare(dest)
        print('Frozen easy cohort:', trial.read(dest/'overlap.json'), flush=True)
        if not args.prepare_only:
            trial.evaluate(dest, spec)

