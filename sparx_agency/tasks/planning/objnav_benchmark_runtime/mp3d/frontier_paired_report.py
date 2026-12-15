"""Post-process completed closed loops. Privileged viewpoint paths are never fed to search.

Run with the Habitat interpreter: python -m ...mp3d.frontier_paired_report RUN_DIR.
Reject partial/duplicate/mixed runs. A direction is the first nonzero horizontal
segment of the nearest-viewpoint geodesic, not the straight line to a goal object.
"""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
from importlib import import_module
import json
import math
from pathlib import Path
import shutil

import numpy as np

from sparx_agency.core.planning.object_search.frontier_views.settings import VIEW_TARGET
from sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_decision_trace import held_frontier_goal
from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.geodesic import view_point_positions
from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.coordinates import enu_to_habitat, habitat_to_enu
from sparx_agency.tasks.planning.objnav_benchmark_runtime.hm3d.episode_levels import open_pathfinder
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.dataset import MP3DDataset
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_paired import ARMS
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import protocol_for


def rows(path: Path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def direction_query(pathfinder, ends):
    path = import_module('habitat_sim').MultiGoalShortestPath()
    path.requested_ends = ends

    @lru_cache(maxsize=2048)
    def direction(x, y, z):
        path.requested_start = np.asarray(enu_to_habitat((x, y, z)), dtype=np.float32)
        if not pathfinder.find_path(path) or not math.isfinite(path.geodesic_distance):
            return None
        points = path.points
        a = np.array(habitat_to_enu(points[0])[:2])
        for point in points[1:]:
            d = np.array(habitat_to_enu(point)[:2]) - a
            length = np.linalg.norm(d)
            if length > .01:
                return d / length
        return None
    return direction


def concordance(pairs, *, count_ties=False):
    """Probability-vs-direction pair agreement. Equal probabilities earn half; equal directions are uninformative."""
    correct = total = ties = 0
    for j, (p, a) in enumerate(pairs):
        for q, b in pairs[:j]:
            if abs(a - b) <= 1e-6:
                continue
            total += 1
            ties += p == q
            correct += .5 if p == q else float((p > q) == (a > b))
    return (correct, total, ties) if count_ties else (correct, total)


def episode_stats(row, trace, direction, lifecycle=None, resolution=.1):
    policy = row['agent_info']['policy']
    search = policy['frontier_search']
    ledger = search['nodes']
    settings = lifecycle or {}
    out = Counter(steps=row['steps'], calls=search['calls'], scored_ids=sum(r['scored_step'] is not None for r in ledger.values()),
                  three_views=sum(len(r.get('frames', ())) == VIEW_TARGET for r in ledger.values()),
                  upgrades=sum(max(0, len(r.get('history', ())) - 1) for r in ledger.values()),
                  weak_first=sum(1 for r in ledger.values() if r.get('history') and
                                 (r['history'][0]['quality'] < settings.get('weak_score', .35) or
                                  r['history'][0]['through'] < settings.get('weak_through', .10))),
                  ids=len(ledger), service_failures=policy['exploration_fallback']['stats'].get('frontier_vlm_failures', 0))
    for r in ledger.values():
        if r.get('retired_step') is not None:
            out['retired_' + r['reason']] += 1
        history = r.get('history', ())
        growing = settings.get('mode') == 'three_view'
        cap = settings.get('view_cap', VIEW_TARGET)
        if len(history) > (cap if growing else settings.get('max_scores', 2)):
            raise ValueError('score cap exceeded')
        used = set()
        for j, event in enumerate(history):
            if r.get('retired_step') is not None and r['retired_step'] <= event['step']:
                raise ValueError('scoring on or after retirement')
            poses = {tuple(p) for p in event['poses']}
            if growing:
                names = event['frames']
                previous = history[j-1]['frames'] if j else []
                if not (len(previous) < len(names) <= cap and names[:len(previous)] == previous
                        and len(set(names)) == len(poses) == len(names)):
                    raise ValueError('three-view history does not grow by distinct views')
            if j:
                if not poses - used:
                    raise ValueError('upgraded without a distinct capture pose')
                dp = event['probability'] - history[j-1]['probability']
                dq = event['quality'] - history[j-1]['quality']
                dt = event['through'] - history[j-1]['through']
                if not growing and (dq < -1e-8 or dt < -1e-8 or (dq + 1e-8 < settings.get('score_gain', .15) and
                                                                 dt + 1e-8 < settings.get('through_gain', .20))):
                    raise ValueError('recorded evidence fell short of the frozen upgrade threshold')
                out['quality_gain'] += dq
                out['through_gain'] += dt
                out['raised'] += int(dp > 0)
                out['lowered'] += int(dp < 0)
                out['unchanged'] += int(dp == 0)
                out['sum_abs_delta_probability'] += abs(dp)
            used.update(poses)
    first, seed_first, anchors, last_frames, upgraded_followed = {}, {}, {}, {}, set()
    compared_upgrades = set()
    for t in trace:
        xy = t['pose']['x'], t['pose']['y']
        all_nodes = t['method']['search']['frontier_nodes']
        if len({n['id'] for n in all_nodes}) != len(all_nodes):
            raise ValueError('duplicate current node ID')
        nodes = {n['id']: n for n in all_nodes if n['probability'] is not None}
        for n in all_nodes:
            if n.get('anchor_xy') is not None:
                terminal = ledger[str(n['id'])].get('retired_step')
                if terminal is not None and terminal <= t['step']:
                    raise ValueError('retired identity in inventory')
                if anchors.setdefault(n['id'], n['anchor_xy']) != n['anchor_xy']:
                    raise ValueError('moving anchor')
            if n['state'] == 'pending':
                first.pop(n['id'], None)  # legacy spawn reset could recycle an ID
                seed_first.pop(n['id'], None)
        for i, n in nodes.items():
            names = tuple(n.get('frames', ()))
            if 'frame_floor' in n:
                if any(int(Path(name).stem.split('_')[-1]) < n['frame_floor'] for name in names):
                    raise ValueError('pre-reveal frame on scored ID')
            elif i in last_frames and last_frames[i] != names:
                first.pop(i, None)  # legacy score-once IDs can restart with another frame on spawn handoff
                seed_first.pop(i, None)
            last_frames[i] = names
            first.setdefault(i, n['xy'])
            if n.get('extracted_seed_cell') is not None:
                seed_first.setdefault(i, n['extracted_seed_cell'])
        command = (t.get('command') or {}).get('info', {})
        if (t['method'].get('target_closing') or {}).get('active'):
            out['closing_actions'] += 1
        i = command.get('frontier_id')
        if i is None:
            continue
        goal = (command.get('frontier_goal', nodes[i]['xy']) if i in nodes else
                held_frontier_goal(command, t['method']['search'], ledger, t['step']))
        retired = ledger.get(str(i), {}).get('retired_step')
        if retired is not None and retired <= t['step']:
            raise ValueError('following a retired ID')
        out['follow'] += 1
        history = ledger.get(str(i), {}).get('history') or []
        if len(history) > 1 and history[1]['step'] <= t['step']:
            out['follow_after_upgrade'] += 1
            upgraded_followed.add(i)
        out['drift'] += int(math.dist(first[i], goal) > 1.5)
        if i not in nodes:
            out['extracted_unknown'] += 1
        elif i in seed_first:
            out['extracted_drift'] += int(math.dist(seed_first[i], nodes[i]['extracted_seed_cell'])*resolution > 1.5 + 1e-8)
        elif 'frame_floor' not in nodes[i]:  # the unmodified legacy command location IS the live seed
            out['extracted_drift'] += int(math.dist(first[i], nodes[i]['xy']) > 1.5)
        else:
            out['extracted_unknown'] += 1
        candidates = [n for n in nodes.values() if n['state'] == 'scored' and
                      (ledger.get(str(n['id']), {}).get('visited_step') is None or
                       ledger[str(n['id'])]['visited_step'] > t['step'])]
        if len(candidates) < 2:
            continue
        tangent = direction(*xy, t['pose']['z'])
        if tangent is None:
            out['undefined_direction'] += 1
            continue
        pairs, candidate_ids = [], []
        for n in candidates:
            ray = np.subtract(n['xy'], xy)
            length = np.linalg.norm(ray)
            if length > 1e-6:
                pairs.append((n['probability'], np.dot(tangent, ray)/length))
                candidate_ids.append(n['id'])
        correct, total, ties = concordance(pairs, count_ties=True)
        if total:
            out['direction_decisions'] += 1
            out['direction_agreement_sum'] += correct / total
            out['probability_tie_sum'] += ties / total
        for j, candidate in enumerate(candidate_ids):
            history = ledger.get(str(candidate), {}).get('history') or []
            visible = [h for h in history if h['step'] <= t['step']]
            event = candidate, len(visible)
            if len(visible) < 2 or event in compared_upgrades:
                continue
            old = visible[-2]['probability'], pairs[j][1]
            delta = votes = 0
            for k, other in enumerate(pairs):
                if k != j:
                    new_correct, useful = concordance([other, pairs[j]])
                    old_correct, _ = concordance([other, old])
                    delta += new_correct - old_correct
                    votes += useful
            if votes:
                compared_upgrades.add(event)
                out['matched_update_gain'] += delta / votes
                out['matched_updates'] += 1
    return dict(out, episode_id=row['episode_id'], target=row['target_category'], SR=int(row['success']), SPL=row['spl'],
                upgraded_followed=len(upgraded_followed), bad_stop=int(row['stop_called'] and not row['success']),
                stop=bool(row['stop_called']), dtg=row['distance_to_goal_m'])


def paired(before, after):
    if set(before) != set(after) or not before:
        raise ValueError('paired results require identical nonempty episode IDs')
    by_scene = defaultdict(list)
    wins = losses = 0
    for i in sorted(before):
        if before[i]['target'] != after[i]['target']:
            raise ValueError('target mismatch: ' + i)
        delta = [after[i][key] - before[i][key] for key in ('SR', 'SPL')]
        wins += delta[0] > 0
        losses += delta[0] < 0
        by_scene[i.split('/')[0]].append(delta)
    rng = np.random.default_rng(17)
    bootstrap = np.zeros((10000, 2))
    for values in by_scene.values():
        draws = rng.integers(len(values), size=(len(bootstrap), len(values)))
        bootstrap += np.asarray(values)[draws].sum(axis=1)
    interval = np.percentile(bootstrap / len(before), [2.5, 97.5], axis=0)
    means = np.mean([d for group in by_scene.values() for d in group], axis=0)
    return dict(delta_SR=float(means[0]), delta_SPL=float(means[1]), wins=int(wins), losses=int(losses),
                CI95_SR=interval[:, 0].tolist(), CI95_SPL=interval[:, 1].tolist())


def describe(data):
    def count(k):
        return sum(r.get(k, 0) for r in data)
    def ratio(a, b):
        return count(a)/count(b) if count(b) else None
    return dict(episodes=len(data), successes=count('SR'), SR=count('SR')/len(data), SPL=count('SPL')/len(data),
                calls=count('calls'), steps=count('steps'), calls_per_100=100*ratio('calls', 'steps'),
                follow=count('follow'), drift_over_1_5m=count('drift'), drift_share=ratio('drift', 'follow'),
                extracted_drift=count('extracted_drift'), extracted_drift_measured=count('follow')-count('extracted_unknown'),
                upgrades=count('upgrades'), scored_ids=count('scored_ids'), all_ids=count('ids'), three_views=count('three_views'),
                p_raised=count('raised'), p_lowered=count('lowered'), p_unchanged=count('unchanged'),
                upgraded_ids_later_followed=count('upgraded_followed'), follow_after_upgrade=count('follow_after_upgrade'),
                closing_actions=count('closing_actions'), bad_stops=count('bad_stop'),
                retirements={k: count('retired_'+k) for k in ('reached', 'discovered', 'sealed', 'spawn_reset')},
                mean_abs_delta_p=ratio('sum_abs_delta_probability', 'upgrades'),
                mean_quality_gain=ratio('quality_gain', 'upgrades'), mean_through_gain=ratio('through_gain', 'upgrades'),
                weak_first=count('weak_first'), direction_decisions=count('direction_decisions'),
                direction_concordance=ratio('direction_agreement_sum', 'direction_decisions'),
                probability_tie_share=ratio('probability_tie_sum', 'direction_decisions'),
                matched_updates=count('matched_updates'), update_direction_gain=ratio('matched_update_gain', 'matched_updates'),
                undefined_direction=count('undefined_direction'), failures=count('service_failures'))


def report(root: Path, arms=ARMS, export_dir=None):
    manifest = json.loads((root/'experiment.json').read_text())
    ids = manifest['episode_ids']
    records, result, profiles, resolution = {}, {}, {}, {}
    if len(set(ids)) != 64 or len(ids) != 64:
        raise ValueError('expected 64 distinct frozen starts')
    digest = json.loads((root/'admission.json').read_text())['model']['digest']
    reference = {}
    for arm in arms:
        records[arm], result[arm] = {}, {}
        for path in sorted((root/arm).glob('*/episodes.jsonl')):
            cfg = json.loads((path.parent/'run.json').read_text())['config']
            if not (path.parent/'summary.json').is_file() or not cfg['starts_validated'] or cfg['excluded_unreachable_episode_ids']:
                raise ValueError('unfinished scene or incomplete start validation: ' + str(path))
            method = cfg['method']
            profiles[arm] = method['frontier_search'].get('lifecycle', {})
            if arm == 'baseline':
                if profiles[arm]:
                    raise ValueError('baseline must be a pre-change method record')
            else:
                frozen = json.loads((root/(arm+'.json')).read_text())['frontier_lifecycle']
                if any(profiles[arm].get(k) != v for k, v in frozen.items()):
                    raise ValueError('wrong lifecycle treatment: ' + arm)
            resolution[arm] = method['adaptation']['map_resolution_m']
            if method['llm_identity']['digest'] != digest or cfg['seed'] != manifest['seed'] or method['pipeline_variant'] != 'rpt':
                raise ValueError('run identity mismatch: ' + str(path))
            shared = [cfg[k] for k in ('protocol', 'dataset', 'selected_episode_ids', 'perception', 'renderer', 'runtime',
                                       'starts_validated', 'excluded_unreachable_episode_ids', 'kinematics')]
            shared.extend(method[k] for k in ('detector', 'segmenter', 'segmentation', 'llm', 'ground_truth', 'planner', 'converter'))
            shared.append({k: v for k, v in method['adaptation'].items() if k != 'frontier_lifecycle'})
            shared.append({k: v for k, v in method['frontier_search'].items() if k != 'lifecycle'})
            if shared != reference.setdefault(path.parent.name, shared):
                raise ValueError('unpaired run settings: ' + str(path))
            for r in rows(path):
                i = r['episode_id']
                if r['agent_error'] or i in records[arm]:
                    raise ValueError('agent error or duplicate: %s %s' % (arm, i))
                records[arm][i] = r
        if set(records[arm]) != set(ids):
            raise ValueError('%s is incomplete (%d/64)' % (arm, len(records[arm])))
    home = Path.home()/'datasets'
    for scene in sorted({i.split('/')[0] for i in ids}):
        dataset = MP3DDataset(home/'objectnav/mp3d/v1/val', home/'scene_datasets', protocol_for('v1'), full=False, scenes=[scene])
        selected = [i for i in ids if i.split('/')[0] == scene]
        sim = open_pathfinder(dataset.scene_assets(dataset.episodes[selected[0]])[0])
        try:
            for i in selected:
                ep = dataset.episodes[i]
                query = direction_query(sim.pathfinder, view_point_positions(dataset.goals_for(ep)))
                key = hashlib.sha256(i.encode()).hexdigest()[:12]
                for arm in arms:
                    trace = root/arm/scene/'recordings'/key/'steps.jsonl'
                    result[arm][i] = episode_stats(records[arm][i], rows(trace), query, profiles[arm], resolution[arm])
        finally:
            sim.close()
    summary = {k: describe(list(v.values())) for k, v in result.items()}
    if 'baseline' in summary:
        baseline = summary['baseline']
        baseline['weak_first'] = None  # pre-change records have no stored quality; not zero weak views
        quality_file = root/'baseline_view_quality.json'
        if quality_file.is_file():
            reconstructed = json.loads(quality_file.read_text())
            if set(reconstructed) != set(ids):
                raise ValueError('incomplete baseline quality measurements')
            totals = sum((Counter(v) for v in reconstructed.values()), Counter())
            baseline.update(scored_ids=totals['submitted'], weak_first=totals['weak'], weak_assessed=totals['submitted']-totals['unmatched'],
                            weak_unmatched=totals['unmatched'])
            for i, stats in reconstructed.items():
                result['baseline'][i]['weak_first'] = stats.get('weak', 0)
                result['baseline'][i]['scored_ids'] = stats.get('submitted', 0)
        else:
            for stats in result['baseline'].values():
                stats['weak_first'] = None
    comparisons = {b+' minus '+a: paired(result[a], result[b]) for j, b in enumerate(arms) for a in arms[:j]}
    out = {'arms': summary, 'paired': comparisons, 'episodes': result, 'seed': manifest['seed'], 'model_digest': digest}
    name = 'paired_metrics.json' if tuple(arms) == ARMS else 'paired_metrics_%s.json' % '_'.join(arms)
    (root/name).write_text(json.dumps(out, indent=2, allow_nan=False))
    with (root/Path(name).with_suffix('.csv')).open('w', newline='') as stream:
        keys = ('SR', 'SPL', 'steps', 'calls', 'follow', 'drift', 'extracted_drift', 'weak_first', 'upgrades',
                'upgraded_followed', 'direction_decisions', 'direction_agreement_sum', 'bad_stop')
        writer = csv.writer(stream)
        writer.writerow(['episode_id', 'target', 'arm', *keys])
        for i in ids:
            for arm in arms:
                rec = result[arm][i]
                writer.writerow([i, rec['target'], arm, *(rec.get(k, 0) for k in keys)])
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        compact = {k: v for k, v in out.items() if k != 'episodes'}
        compact['experiment'] = manifest
        probe = (root/'anchor').resolve().parent/'threshold_probe.json'
        if probe.is_file():
            compact['threshold_probe'] = json.loads(probe.read_text())
        compact['sources'] = {}
        for arm in arms:
            source = json.loads(((root/arm).resolve().parent/'experiment.json').read_text())
            control = source.get('arm_sources', {}).get(arm, arm) == 'baseline'
            compact['sources'][arm] = dict(head=source['baseline'] if control else source.get('candidate_head', source['baseline']),
                                           modified={} if control else source['candidate_files'], lifecycle=profiles[arm])
        (export_dir/'metrics.json').write_text(json.dumps(compact, indent=2, allow_nan=False) + '\n')
        shutil.copyfile(root/Path(name).with_suffix('.csv'), export_dir/'episodes.csv')
    print(json.dumps({k: out[k] for k in ('arms', 'paired')}, indent=2))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--arms', nargs='+', default=ARMS)
    p.add_argument('--export-dir', type=Path, help='Write compact metrics.json and episodes.csv')
    options = p.parse_args()
    report(options.root, options.arms, options.export_dir)















