"""Read-only entry 063 audit. No policy imports this file or receives these annotations."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
from statistics import mean

import numpy as np

from sparx_agency.core.mapping.detection.ascent_releases import RELEASES
from sparx_agency.core.planning.objnav.camera_geometry import project_to_image
from sparx_agency.core.planning.objnav.types.pose import AgentPose
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import digest, read, require
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.dataset import MP3DDataset
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_diagnostics import (
    POSE_FIELDS, check_pose, recording)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import protocol_for
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.single_storey_failures import (
    box_distance, enu, house_boxes, load_goals)


def primary(root: Path):
    """Choose shard journals OR a scene journal, never a recursive glob. O(files log files)."""
    for scene in sorted(root.iterdir()):
        shards = sorted(d / 'episodes.jsonl' for d in scene.glob('shard_*') if d.is_dir())
        if shards:
            require(all(f.is_file() for f in shards), 'Missing shard in ' + str(scene))
            yield from shards
        elif (scene / 'episodes.jsonl').is_file():
            yield scene / 'episodes.jsonl'


def replay_gain(poses, shortest):
    """Conditional SPL at t=499, assuming an unchanged prefix; not a score. O(steps)."""
    require([int(p['step']) for p in poses] == list(range(501)), 'Incomplete 500-action trajectory')
    p = poses[499]
    if p['distance_to_goal_m'] not in (None, '') and 0. <= float(p['distance_to_goal_m']) < .1:
        distance = max(shortest, float(p['path_length_m']))
        require(distance > 0 and shortest >= 0, 'Invalid path for substitution')
        return shortest / distance
    return None


def terminal_audit(c, poses, goals, boxes):
    """Test provenance against each actual source view and eligible OBBs. O(instances)."""
    point, source = c['trace']['stop_xyz'], c['trace']['range_source']
    camera = protocol_for('v1').camera()
    output = dict(stored=not c['visible'], different_frame=source['step'] != c['checked_view'],
                  score=c['match_score'], offset_m=math.dist(point[:2], c['goal_xy']))
    for name, step, box in [('source', source['step'], source['bbox']), ('verifier', c['checked_view'], c['bbox'])]:
        require(0 <= step < len(poses) - 1, 'Bad terminal provenance')
        pose = AgentPose(**{k: float(poses[step][k]) for k in POSE_FIELDS})
        pixels, z = project_to_image(np.asarray([point]), camera, pose)
        u, v = pixels[0]
        output['outside_' + name] = not (z[0] > 0 and box[0] - .01 <= u < box[2] + .01
                                         and box[1] - .01 <= v < box[3] + .01)
    eligible = [boxes[int(g['object_id'])] for g in goals]
    require(all(math.dist(enu(g['position']), b[0]) < .002 for g, b in zip(goals, eligible)), 'OBB frame error')
    output['obb_m'] = min(box_distance(point, b) for b in eligible)
    return output


def signature(cfg, scene, receipt):
    """Pin starts by release bytes and protocol; check live trial identities. O(files)."""
    method = cfg['method']
    expected = protocol_for('v1').with_split(cfg['split'])
    require(cfg['protocol'] == asdict(expected) and cfg['starts_validated'] and cfg['seed'] == 17
            and not cfg['excluded_unreachable_episode_ids'] and cfg['navmesh_by_scene'][scene]['mode'] == 'agent',
            'Unexpected start, protocol or navmesh')
    mask = method['segmenter']['metadata']
    detector = method['detector']['metadata']
    llm = method['llm']
    require(not method['ground_truth_semantics'] and not method.get('llm_answers') and method['segmentation']['enabled']
            and method['target_closing']['method'] == detector['backend'] == 'ascent'
            and method['pipeline_variant'] == 'rpt' and llm['num_ctx'] == 8192 and llm['temperature'] == 0
            and llm['seed'] == 17 and llm['model'] == 'qwen3-vl:8b-instruct', 'Not live ASCENT')
    for policy in (method, cfg['policy']):
        for lifecycle in (policy['adaptation']['frontier_lifecycle'], policy['frontier_search']['lifecycle']):
            require(not lifecycle['micro_frontier_pruning'], 'Unexpected pruning')
            if receipt:
                require(lifecycle.get('partition', 'baseline') == receipt['block'], 'Partition drift')
    if receipt:
        require(detector['preprocessing'].get('agreement', 'off') == receipt.get('agreement', 'off')
                == method['ascent_perception'].get('agreement', 'off'), 'Acquisition mode drift')
        require(cfg['source_sha256'] == receipt['source'] and cfg['split'] == receipt['split']
                and method['llm_identity']['digest'] == receipt['served_digest']
                and ('mobile_sam_revision' in mask) == (receipt['sam'] == 'native'), 'Worker drift')
    files = {Path(f['path']).name: f['sha256'] for f in cfg['dataset']['files']}
    assets = [files[name] for name in (cfg['split'] + '.json.gz', scene + '.json.gz', scene + '.glb', scene + '.navmesh')]
    weights = {k: v['checkpoint_sha256'] for k, v in detector['components'].items() if 'checkpoint_sha256' in v}
    require(all(weights.get(k) == release.sha256 for k, release in RELEASES.items()), 'Wrong native releases')
    return digest([assets, cfg['protocol'], cfg['evaluation'], cfg['navmesh_by_scene'][scene], cfg['agent_converter'],
                   cfg['seed'], weights, mask['checkpoint_sha256'], method['llm_identity']['digest']])


def stop_kind(row, closing, mandatory):
    """Classify the action actually sent and fail closed on impossible receipts. O(1)."""
    counts = closing['counts']
    target, budget = counts['stops'], counts.get('last_step_stops', 0)
    stopped = row['stop_called']
    require(row['action_counts']['STOP'] == int(stopped) and 0 < row['steps'] <= 500
            and target + budget <= int(stopped) and (stopped or row['steps'] == 500)
            and (not budget or (row['steps'] == 500 and closing['phase'] == 'LAST_STEP'))
            and (not mandatory or row['steps'] < 500 or budget == 1), 'Invalid STOP: ' + row['episode_id'])
    return 'target' if target else 'budget' if budget else 'other' if stopped else 'limit'


def compact(r, folder, protocol, audit, mandatory):
    """Validate a primary row against its recording and native metrics. O(actions)."""
    key = r['episode_id']
    rec = recording(folder, key)
    summary = read(rec / 'trace_summary.json')
    require(not r['agent_error'] and not summary['transport_errors'] and summary['episode_id'] == key
            and not summary['pruning_reasons'] and sum(summary['actions'].values()) == r['steps'] <= 500
            and Counter(summary['actions']) == Counter({k: v for k, v in r['action_counts'].items() if v})
            and r['native_metrics']['success'] == r['success']
            and math.isclose(r['native_metrics']['spl'], r['spl'], abs_tol=1e-6), 'Invalid execution: ' + key)
    with (rec / 'trajectory.csv').open() as stream:
        poses = list(csv.DictReader(stream))
    require([int(p['step']) for p in poses] == list(range(r['steps'] + 1)), 'Missing pose: ' + key)
    c = r['agent_info']['policy']['target_closing']
    stop = stop_kind(r, c, mandatory)
    result = dict(category=r['target_category'], scene=r['scene_id'], protocol=protocol,
                  start=[float(poses[0][k]) for k in POSE_FIELDS], stop=stop,
                  calls=summary['calls'].get('/api/chat', 0), **{k: r[k] for k in ('success', 'spl', 'steps', 'wall_s')})
    if audit and stop == 'limit':
        result['counterfactual'] = replay_gain(poses, r['shortest_path_m'])
    if audit and stop == 'target':
        data, boxes = audit
        category = data['episodes'][int(key.split('/')[1])]['object_category']
        require(category == r['target_category'], 'Goal identity mismatch: ' + key)
        result['geometry'] = terminal_audit(c, poses, data['goals_by_category'][r['scene_id'] + '.glb_' + category], boxes)
    return result


def released_targets(cfg):
    """Load every official scene/content index from the installed validation release. O(episodes)."""
    files = [Path(f['path']) for f in cfg['dataset']['files']]
    directory = next(f.parent for f in files if f.name == 'val.json.gz')
    ds = MP3DDataset(directory, None, protocol_for('v1'), require_scenes=False)
    return {k: e.category for k, e in ds.episodes.items()}


def records(root, ids=None, data=None):
    """Load each selected primary exactly once; never silently drop failures. O(total actions)."""
    receipt_path = root.parent / 'receipt.json'
    receipt = read(receipt_path) if receipt_path.is_file() else None
    rows, seen = {}, set()
    targets = None
    last_scene, audit = None, None
    for journal in primary(root):
        folder = journal.parent
        scene = folder.parent.name if folder.name.startswith('shard_') else folder.name
        meta = read(folder / 'run.json')
        cfg = meta['config']
        require(meta.get('finished_utc'), 'Unfinished worker: ' + str(folder))
        protocol = signature(cfg, scene, receipt)
        mandatory = cfg['method']['ascent_closing'].get('stop_on_last_step', False)
        if receipt and receipt.get('selection') == 'full':
            require(mandatory and receipt['development_note'].strip(), 'Missing STOP flag or disclosure')
            if targets is None:
                targets = released_targets(cfg)
                require(digest(targets) == receipt['targets_sha256'] and targets == read(root.parent / 'targets.json'),
                        'Published target selection changed after launch')
        if data and last_scene != scene:
            audit = (load_goals(data / 'objectnav/mp3d/v1' / cfg['split'], scene),
                     house_boxes(data / 'scene_datasets/mp3d', scene))
            last_scene = scene
        keys = []
        with journal.open() as stream:
            for r in map(json.loads, stream):
                key = r['episode_id']
                require(re.fullmatch(re.escape(scene) + '/[0-9]{6}', key) and r['scene_id'] == scene
                        and r['split'] == cfg['split'] and key not in seen, 'Duplicate or misplaced row: ' + key)
                keys.append(key)
                seen.add(key)
                if targets is not None:
                    require(targets.get(key) == r['target_category'], 'Wrong release target: ' + key)
                if ids is None or key in ids:
                    rows[key] = compact(r, folder, protocol, audit, mandatory)
        require(keys == cfg['selected_episode_ids'], 'Incomplete or reordered worker: ' + str(folder))
    require(rows and (ids is None or rows.keys() == set(ids)), 'Missing requested starts')
    if receipt:
        expected = root.parent / 'ids.json'
        if expected.exists():
            selection = read(expected)
            require(len(selection) == len(seen) and seen == set(selection), 'Incomplete trial')
            if 'selection' in receipt:
                require(digest(selection) == receipt['selection'], 'Changed selection')
        else:
            require(targets is not None and receipt['split'] == 'val' and targets.keys() == seen
                    and len(seen) == 2195, 'Incomplete validation')
    return rows


def metrics(rows):
    """Aggregate the native results, not the diagnostic counterfactual. O(episodes)."""
    return dict(n=len(rows), successes=sum(r['success'] for r in rows), sr=mean(r['success'] for r in rows),
                spl=mean(r['spl'] for r in rows), steps=sum(r['steps'] for r in rows),
                worker_s=sum(r['wall_s'] for r in rows), vlm_calls=sum(r['calls'] for r in rows),
                wrong_target=sum(r['stop'] == 'target' and not r['success'] for r in rows),
                budget_stops=sum(r['stop'] == 'budget' for r in rows),
                budget_wins=sum(r['stop'] == 'budget' and r['success'] for r in rows))


def paired(before, after):
    """Pair only identical populations, starts, targets and evaluation contracts. O(n log n)."""
    require(before and before.keys() == after.keys(), 'Unmatched populations')
    gains, losses, shared = [], [], []
    for key in sorted(before):
        a, b = before[key], after[key]
        require(all(a[k] == b[k] for k in ('category', 'scene', 'protocol')), 'Pair drift: ' + key)
        check_pose(a['start'], b['start'])
        if a['success'] != b['success']:
            (gains if b['success'] else losses).append(key)
        elif a['success']:
            shared.append(b['spl'] - a['spl'])
    return dict(before=metrics(list(before.values())), after=metrics(list(after.values())), gains=gains, losses=losses,
                shared_wins=len(shared), shared_spl_delta=mean(shared) if shared else None)


def diagnostics(rows):
    """Report evidence separated by success, without changing a single episode. O(episodes)."""
    gains = {k: r['counterfactual'] for k, r in rows.items() if r.get('counterfactual') is not None}
    out = dict(potential_gains=gains, delta_spl=sum(gains.values()) / len(rows))
    for ok in (True, False):
        points = [r['geometry'] for r in rows.values() if r['success'] == ok and 'geometry' in r]
        out['target_wins' if ok else 'target_losses'] = dict(
            n=len(points), beyond_half_m=sum(p['obb_m'] > .5 for p in points),
            scores=Counter(p['score'] for p in points),
            **{k: sum(p[k] for p in points) for k in ('stored', 'different_frame', 'outside_source', 'outside_verifier')})
    return out


def main():
    """Print machine-readable paired statistics and optional offline audits. O(total actions)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--before', type=Path)
    parser.add_argument('--baseline-superset', action='store_true')
    parser.add_argument('--audit-data', type=Path)
    args = parser.parse_args()
    rows = records(args.run, data=args.audit_data)
    result: dict = dict(measured=metrics(list(rows.values())))
    if args.audit_data:
        result['offline_only'] = diagnostics(rows)
    if args.before:
        old = records(args.before, ids=set(rows) if args.baseline_superset else None)
        result.update(paired(old, rows))
        for field in ('category', 'scene'):
            groups = result[field] = {}
            for name in sorted({r[field] for r in rows.values()}):
                group = {i: r for i, r in rows.items() if r[field] == name}
                groups[name] = paired({i: old[i] for i in group}, group)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
