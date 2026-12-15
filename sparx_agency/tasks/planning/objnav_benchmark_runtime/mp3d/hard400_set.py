"""Evaluator-only difficulty selection. No new-policy outcomes or policy-facing map inputs."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median, mean

import numpy as np

from sparx_agency.tasks.planning.objnav_benchmark.results_io import write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.geodesic import view_point_positions
from sparx_agency.tasks.planning.objnav_benchmark_runtime.hm3d.episode_levels import open_pathfinder
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.dataset import MP3DDataset
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_paired import TAG
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import protocol_for
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.single_storey_set import DEFAULT_LEVELS, qualifies, read_levels
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import stage_dir
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_runtime import TAGS

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
MODELS = (TAG, *TAGS)
SIZE = 400


def sha(path: Path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def historic(root: Path, labels):
    """Use merged scene journals only; shard copies are not independent episodes."""
    evidence, sources = defaultdict(list), {}
    for tag in MODELS:
        out = root/'mp3d_v1_val_4090' if tag == TAG else stage_dir(root/'mp3d_v1_val_gt_vlm_sequence', tag)
        summary = json.loads((out/'campaign_summary.json').read_text())
        if not summary['complete'] or summary['episodes'] != len(labels):
            raise ValueError(f'incomplete screening cohort: {tag}')
        seen, hashes = set(), {}
        for path in sorted(out.glob('*/episodes.jsonl')):
            cfg = json.loads((path.parent/'run.json').read_text())['config']['method']
            if cfg['llm_identity']['model'] != tag or 'lifecycle' in cfg['frontier_search']:
                raise ValueError(f'not an historical baseline for {tag}: {path}')
            hashes[path.parent.name] = sha(path)
            with path.open() as f:
                for line in f:
                    r = json.loads(line)
                    i = r['episode_id']
                    if (i in seen or labels.get(i) != r['target_category'] or r['agent_error'] or
                            r['scene_id'] != path.parent.name or not 0 <= r['spl'] <= 1):
                        raise ValueError(f'invalid screening record {tag} {i}')
                    seen.add(i)
                    solves = r['agent_info']['policy']['solver_records']
                    widths = [len(set(s['order'])) for s in solves if s['source'] == 'rpt_star']
                    evidence[i].append((int(not r['success']), r['spl'], max(widths, default=0), sum(w >= 3 for w in widths)))
        if seen != set(labels):
            raise ValueError(f'wrong screening episode identities: {tag}')
        sources[tag] = hashes
    return evidence, sources


def floor_polygons(path):
    """S/F surfaces and ordered V records in Matterport's native Z-up frame. P records are panoramas, not portals."""
    surfaces, vertices = {}, defaultdict(list)
    with path.open() as f:
        for line in f:
            if line.startswith('S '):
                v = line.split()
                if v[4] == 'F':
                    surfaces[int(v[1])] = int(v[2])
            elif line.startswith('V '):
                v = line.split()
                vertices[int(v[2])].append(tuple(map(float, v[4:7])))
    return [(region, np.asarray(vertices[surface], dtype=np.float32)) for surface, region in surfaces.items()
            if len(vertices[surface]) >= 3]


def path_regions(points, polygons):
    """Count distinct annotated regions traversed for at least 0.4 m, not rooms inferred by a policy."""
    import cv2
    # Habitat (x, up, z) -> .house (x, -z, up), the published stage's up/front convention.
    samples, lengths = [], []
    for a, b in zip(points, points[1:]):
        length = np.linalg.norm(b-a)
        n = max(1, math.ceil(length/.25))
        samples.extend(a + ((np.arange(n)+.5)/n)[:, None]*(b-a))
        lengths.extend([length/n] * n)
    if not samples:
        return 0
    xyz, lengths = np.asarray(samples), np.asarray(lengths)
    xy = np.column_stack((xyz[:, 0], -xyz[:, 2]))
    rooms = set()
    for i, verts in polygons:
        hull = np.ascontiguousarray(verts[:, :2], dtype=np.float32)
        near = np.flatnonzero((abs(xyz[:, 1]-np.median(verts[:, 2])) <= .45) &
                              (xy >= hull.min(axis=0)).all(axis=1) & (xy <= hull.max(axis=0)).all(axis=1))
        if sum(lengths[k] for k in near if cv2.pointPolygonTest(hull, tuple(map(float, xy[k])), False) >= 0) >= .4:
            rooms.add(i)
    return len(rooms)


def features(levels, excluded, histories, data):
    import habitat_sim
    eligible = defaultdict(list)
    for r in levels:
        i = r['episode']
        if (i not in excluded and qualifies(r) and math.isfinite(float(r['geodesic_m'])) and float(r['geodesic_m']) >= 3
                and sum(h[3] > 0 for h in histories[i]) >= 2):
            eligible[i.split('/')[0]].append(i)
    result = []
    for scene, ids in sorted(eligible.items()):
        ds = MP3DDataset(data/'objectnav/mp3d/v1/val', data/'scene_datasets', protocol_for('v1'), full=False, scenes=[scene])
        mesh, _ = ds.scene_assets(ds.episodes[ids[0]])
        polys = floor_polygons(mesh.with_suffix('.house'))
        sim = open_pathfinder(mesh)
        queries = {}
        try:
            for i in sorted(ids):
                ep = ds.episodes[i]
                if ep.goals_key not in queries:
                    q = queries[ep.goals_key] = habitat_sim.MultiGoalShortestPath()
                    q.requested_ends = view_point_positions(ds.goals_for(ep))
                q = queries[ep.goals_key]
                q.requested_start = np.asarray(ep.start_position, np.float32)
                if not sim.pathfinder.find_path(q) or not math.isfinite(q.geodesic_distance):
                    continue
                pts = np.asarray(q.points)
                if (not len(pts) or np.max(abs(pts[:, 1] - ep.start_position[1])) > .20001 or
                        abs(q.geodesic_distance - ep.published_geodesic_m) > .001):
                    continue
                values = histories[i]
                failures = sum(h[0] for h in values)
                spl = median(h[1] for h in values)
                width = median(h[2] for h in values)
                rooms = path_regions(pts, polys)
                # Outcomes are primary; distance, genuine path regions and repeated choices break the ceiling.
                d = float(q.geodesic_distance)
                rank = .50*(1-spl) + .23*min(d/18, 1) + .17*min(max(rooms-1, 0)/3, 1) + .10*min(width/10, 1)
                result.append(dict(episode=i, scene=scene, target=ep.category, failures=failures, historical_median_spl=spl,
                                   history_failed=''.join(str(h[0]) for h in values), geodesic_m=round(d, 4),
                                   path_regions=rooms, median_peak_frontiers=width, difficulty=round(rank, 9)))
        finally:
            sim.close()
    return result


def choose(pool, size=SIZE, scene_min=12, scene_max=90):
    order = sorted(pool, key=lambda x: (-x['failures'], -x['difficulty'], x['episode']))
    if len({r['episode'] for r in order}) != len(order):
        raise ValueError('duplicate survey episode')
    keep, counts = {}, Counter()
    for cutoff in (scene_min, scene_max):
        for r in order:
            i, s = r['episode'], r['scene']
            if i not in keep and counts[s] < cutoff and len(keep) < size:
                keep[i] = r
                counts[s] += 1
    if len(keep) != size:
        raise ValueError('not enough qualifying episodes; do not pad the cohort')
    return [keep[i] for i in sorted(keep)]


def build(output, runs, data):
    levels = read_levels(DEFAULT_LEVELS)
    old = json.loads((HERE/'results/mp3d_anchor_paired64_20261130/metrics.json').read_text())['experiment']['episode_ids']
    evidence, sources = historic(runs, {r['episode']: r['category'] for r in levels})
    pool = features(levels, set(old), evidence, data)
    selected = choose(pool)
    output.mkdir(parents=True, exist_ok=True)
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=selected[0].keys(), lineterminator='\n')
    writer.writeheader(); writer.writerows(selected)
    ids = [r['episode'] for r in selected]
    meta = dict(rule='historical failure votes first; composite SPL/distance/regions/frontiers; 12 reserved per scene, cap 90',
                solver_gate='at least two historical policies made an RPT* solve with >=3 different candidates',
                path_gate='flat house/floor survey, d0 >=3 m; current agent navmesh all path heights within 0.2 m and d0 agrees to 1 mm',
                source_commits='older full-split legacy VLM survey; screening only, never reuse scored rows',
                model_order=MODELS, historical_journal_sha256=sources, levels_sha256=sha(DEFAULT_LEVELS),
                eligible=len(pool), excluded_tuning_ids=old, n=len(ids), scenes=dict(Counter(r['scene'] for r in selected)),
                targets=dict(Counter(r['target'] for r in selected)), failure_votes=dict(Counter(r['failures'] for r in selected)),
                any_failure=sum(r['failures']>0 for r in selected), low_spl=sum(r['historical_median_spl']<=.35 for r in selected),
                multi_region=sum(r['path_regions']>=2 for r in selected), median_geodesic_m=median(r['geodesic_m'] for r in selected),
                historical_mean_sr=1-mean(r['failures'] for r in selected)/len(MODELS))
    for name, content in [('hard400_v1.json', json.dumps(ids, indent=2)), ('hard400_v1.csv', text.getvalue().rstrip()),
                          ('hard400_v1.meta.json', json.dumps(meta, indent=2))]:
        path = output/name
        if path.exists() and path.read_text().rstrip() != content.rstrip():
            raise ValueError(f'refusing to overwrite a different frozen cohort: {path}')
        write_atomically(path, content)
    print(json.dumps({k:v for k,v in meta.items() if k not in ('historical_journal_sha256','excluded_tuning_ids')}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=HERE/'sets')
    p.add_argument('--runs', type=Path, default=REPO/'runs')
    p.add_argument('--data', type=Path, default=Path.home()/'datasets')
    args = p.parse_args()
    build(args.output, args.runs, args.data)
