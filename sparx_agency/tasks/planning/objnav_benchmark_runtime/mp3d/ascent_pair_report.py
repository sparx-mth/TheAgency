"""Read the primary journals, never run an agent or re-score a success radius."""
from __future__ import annotations

import copy
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from statistics import mean

from sparx_agency.tasks.planning.objnav_benchmark.results_io import EpisodeRecord, write_atomically

ARMS = ("ascent-legacy-closing", "ascent")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(memoryview(json.dumps(value, sort_keys=True, allow_nan=False).encode())).hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def save(path, value):
    write_atomically(path, json.dumps(value, sort_keys=True, indent=2, allow_nan=False))


def write_ids(path, ids):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(''.join(i + '\n' for i in ids))  # an empty list is a zero-byte file
    tmp.replace(path)


def common_config(cfg, plan, arm, scene, ids):
    """Content-shard bytes plus ordered indices pin start position, rotation and category."""
    from sparx_agency.core.mapping.detection.ascent_releases import RELEASES

    require(cfg['source_sha256'] == plan['source_sha256'] and cfg['selected_episode_ids'] == ids and
            cfg['seed'] == plan['seed'] and cfg['starts_validated'] and not cfg['excluded_unreachable_episode_ids'] and
            cfg['protocol'] == plan['protocol'] and cfg['evaluation'] == plan['evaluation'],
            f'{arm}/{scene}: source, selected starts, seed or evaluator changed')
    files = {Path(f['path']).name: f['sha256'] for f in cfg['dataset']['files']}
    for name in ('val.json.gz', scene+'.json.gz', scene+'.glb', scene+'.navmesh'):
        require(files.get(name) and files[name] == plan['files'][name], f'{scene}: changed dataset asset {name}')
    m = copy.deepcopy(cfg['method'])
    tc = 'legacy' if arm == ARMS[0] else 'ascent'
    require(m['target_closing'].pop('method') == m['adaptation']['target_closing'].pop('method') == tc,
            f'{arm}: wrong closing method')
    det, mask = m['detector']['metadata'], m['segmenter']['metadata']
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.pipeline import FRONTIER_MODEL
    if plan['model'] == FRONTIER_MODEL:
        require(m['llm']['backend'] == 'blip2' and m['llm']['base_url'] == m['detector_url'] and
                m['blip2']['weights']['blip2_pretrained.pth'] == plan['model_digest'], 'Wrong shared BLIP-2 host')
    else:
        require(m['llm']['num_ctx'] == 8192 and m['llm']['seed'] == plan['seed'] and
                m['llm']['temperature'] == 0, 'Historical VLM settings changed')
    require(det['backend'] == 'ascent' and all(det['components'][k]['checkpoint_sha256'] == r.sha256
            for k, r in RELEASES.items()) and mask['checkpoint_sha256'] == plan['mask_sha256'] and
            det['preprocessing'].get('picture_retry') == plan['picture_retry'] and
            m['segmentation']['enabled'] and not m['ground_truth_semantics'] and not m.get('llm_answers') and
            m['llm_identity']['digest'] == plan['model_digest'] and m['llm']['model'] == plan['model'] and
            m['adaptation']['multifloor'] == plan['multifloor'] and m['allow_stair_traversal'] == plan['stairs'] and
            m['pipeline_variant'] == 'rpt', f'{arm}: wrong detector, masks, VLM or policy')
    require(cfg['recording']['enabled'] and not cfg['recording']['video'], 'need log-only recordings')
    if 'detector_receipt' in plan:
        receipt, prep, conf = plan['detector_receipt'], det['preprocessing'], det['detector_config']
        require(cfg.get('checkpoint_protocol') == 'artifacts-before-score/v1' and not cfg['lean_records'] and
                m['detector']['device'] == 'cuda:0' and m['segmenter']['device'] == 'cpu' and
                [conf['closed']['conf_thresh'], conf['open_vocab_config']['conf_thresh'], prep['stair_threshold']] == receipt['gates'] and
                prep['caption'] == receipt['caption'] and prep['goal_names'] == receipt['categories'] and
                prep['closed_prompts'] == receipt['closed_prompts'] and prep['open_prompts'] == receipt['open_prompts'] and
                [conf['closed']['model_path'], conf['open_vocab_config']['model_path']] == plan['weight_paths'] and
                [m['llm']['base_url'], m['detector_url'], m['segmenter_url']] == plan['endpoints'] and
                'ascent_closing' in m, f'{arm}/{scene}: wrong native inference or recording contract')
    # These are closing descriptions; the actual services, including mask configuration,
    # prompts, inference thresholds and their checkpoint/implementation receipts stay in m.
    for k in ('ascent_closing', 'perception_fusion'):
        m.pop(k, None)
    for k in ('scope', 'depth'):
        m['segmentation'].pop(k, None)
    return digest([m, cfg['agent_converter'], cfg['runtime'], cfg['renderer'], cfg['kinematics']])


def compact(row):
    if row.agent_error or row.termination == 'agent_error':
        return {'error': row.agent_error or 'agent_error'}
    target_stop = False
    if row.stop_called:
        closing = row.agent_info['policy']['target_closing']
        target_stop = closing['active'] and closing['phase'] == 'STOP'
    return dict(success=row.success, spl=row.spl, steps=row.steps, wrong_stop=bool(target_stop and not row.success),
                termination=row.termination, dtg=row.distance_to_goal_m)


def worker_manifest(directory, *, final=False):
    """MetricsLogger._start creates an EMPTY journal before installing run.json atomically.

    Nothing is scored during that window. Never waive identity checks on a row
    or on an allegedly finished worker. Re-read once if the writer advanced
    between our failed read and our journal stat.
    """
    path = directory / 'run.json'
    try:
        return read(path)
    except FileNotFoundError:
        journal = directory / 'episodes.jsonl'
        if not final and not (directory/'summary.json').exists() and (not journal.exists() or journal.stat().st_size == 0):
            return None
        return read(path)  # missing with scored data is an error; malformed metadata is never ignored


def recorded_start(directory, i, scene, target):
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_diagnostics import POSE_FIELDS, recording

    rec = recording(directory, i)
    meta = read(rec/'episode.json')
    with (rec/'trajectory.csv').open(newline='') as trajectory:
        first = next(csv.DictReader(trajectory))
    require(first['step'] == '0' and (meta['episode_id'], meta['scene'], meta['target']) ==
            (i, scene, target), f'{rec}: mismatched reset recording')
    return [float(first[k]) for k in POSE_FIELDS]


def arm_scores(root: Path, plan: dict, arm: str, controls: dict, *, final=False):
    result = {}
    arm_root = root / arm
    dirs = {p.parent for pattern in ('*/episodes.jsonl', '*/run.json', '*/summary.json') for p in arm_root.glob(pattern)}
    if final:
        dirs.update(arm_root / i.split('/')[0] for i in plan['ids'])
    for directory in sorted(dirs):
        path, scene = directory / 'run.json', directory.name
        ids = [i for i in plan['ids'] if i.split('/')[0] == scene]
        require(ids, f'unexpected scene {path}')
        manifest = worker_manifest(directory, final=final)
        if manifest is None:
            continue
        cfg = manifest['config']
        signature = common_config(cfg, plan, arm, scene, ids)
        require(controls.setdefault('common', signature) == signature, f'{path}: unpaired service/policy settings')
        nav = digest(cfg['navmesh_by_scene'][scene])
        require(controls.setdefault(scene, nav) == nav, f'{path}: unpaired navmesh')
        journal = path.with_name('episodes.jsonl')
        # Snapshot the finish marker BEFORE opening the journal (finish can race this scan).
        finished = path.with_name('summary.json').is_file()
        require(not final or finished, f'{path}: worker did not finish')
        if not journal.is_file():
            require(not finished, f'{path}: finished worker without journal')
            continue
        with journal.open('rb') as f:
            for n, line in enumerate(f):
                if not line.endswith(b'\n'):
                    require(not finished, f'{journal}: uncommitted final row')
                    break  # concurrent, uncommitted tail; never skip a corrupt committed row
                row = EpisodeRecord.from_row(json.loads(line))
                i = row.episode_id
                require(n < len(ids) and i == ids[n] and i not in result and row.scene_id == scene and
                        row.target_category == plan['original'][i]['target'] and row.benchmark == 'mp3d_v1' and
                        row.split == 'val', f'{journal}: duplicate, foreign or reordered episode {i}')
                result[i] = compact(row)
                if 'error' not in result[i]:
                    result[i]['start'] = recorded_start(directory, i, scene, row.target_category)
        if finished:
            require(all(i in result for i in ids), f'{path}: finished scene has missing scores')
        if final:
            require(manifest['finished_utc'] and manifest['n_episodes'] == len(ids) ==
                    read(directory/'summary.json')['overall']['n_episodes'], f'{path}: unfinished worker metadata')
    return result


def stats(rows):
    rows = list(rows)
    return dict(n=len(rows), SR=mean(r['success'] for r in rows) if rows else None,
                SPL=mean(r['spl'] for r in rows) if rows else None,
                target_stops_outside_zone=sum(r['wrong_stop'] for r in rows) if rows else None,
                total_steps=sum(r['steps'] for r in rows) if rows else None,
                mean_steps=mean(r['steps'] for r in rows) if rows else None)


def paired(before, after, ids):
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_diagnostics import check_pose

    matched = [i for i in ids if i in before and i in after and 'error' not in before[i] and 'error' not in after[i]]
    for i in matched:
        if 'start' in before[i] and 'start' in after[i]:
            check_pose(before[i]['start'], after[i]['start'])
    gains = [i for i in matched if after[i]['success'] and not before[i]['success']]
    losses = [i for i in matched if before[i]['success'] and not after[i]['success']]
    return dict(matched=len(matched), gained_ids=gains, lost_ids=losses,
                gained=len(gains) if matched else None, lost=len(losses) if matched else None,
                net=len(gains)-len(losses) if matched else None,
                before=stats(before[i] for i in matched), after=stats(after[i] for i in matched))


def publish(root, against=None):
    plan = read(root / 'trial.json')
    ids, cohort, original = plan['ids'], plan['cohort'], plan['original']
    cohort_set = set(cohort)
    require(read(root / 'episode_ids.json') == ids, 'selection file differs from frozen plan')
    out = root / 'share'
    out.mkdir(exist_ok=True)
    controls, arms = {}, {}
    buf = io.StringIO(); table = csv.writer(buf, lineterminator='\n')
    table.writerow(['arm', 'episode_id', 'target', 'loss698', 'original_success', 'state', 'success', 'spl',
                    'steps', 'target_stop_outside_zone', 'termination', 'dtg_m', 'error'])
    summary = {'selection': plan['selection'], 'selected': len(ids), 'historical_698': plan['historical_698'], 'arms': {}}
    for arm in ARMS:
        rows = arms[arm] = arm_scores(root, plan, arm, controls)
        failed = [i for i in cohort if i in rows and rows[i].get('success') is False]
        write_ids(out / (arm + '_failed_698_ids.txt'), failed)
        errors = [i for i in ids if 'error' in rows.get(i, {})]
        pending = [i for i in ids if i not in rows]
        for i in ids:
            r = rows.get(i, {})
            state = 'pending' if not r else 'error' if 'error' in r else 'success' if r['success'] else 'failed'
            table.writerow([arm, i, original[i]['target'], i in cohort_set, original[i]['success'], state,
                            *(r.get(k) for k in ('success','spl','steps','wrong_stop','termination','dtg','error'))])
        summary['arms'][arm] = dict(state='pending' if not rows else 'partial' if pending else 'errors' if errors else 'complete',
                                    pending_ids=pending, error_ids=errors, failed_698=len(failed),
                                    vs_original=paired(original, rows, ids), cohort_only=paired(original, rows, cohort),
                                    outside_cohort=paired(original, rows, [i for i in ids if i not in cohort_set]))
    summary['ascent_vs_legacy'] = paired(arms[ARMS[0]], arms[ARMS[1]], ids)
    if against:
        prior = read(against / 'trial.json')
        for k in ('ids', 'original', 'cohort', 'protocol', 'files', 'seed', 'model_digest', 'mask_sha256', 'multifloor', 'stairs'):
            require(prior[k] == plan[k], f'cannot compare trials with different {k}')
        prior_controls = {}
        for arm, name in zip(ARMS, ('legacy_vs_prior_legacy', 'ascent_vs_prior_ascent')):
            previous = arm_scores(against, prior, arm, prior_controls)
            summary[name] = dict(prior=str(against), **paired(previous, arms[arm], ids))
    write_atomically(out / 'outcomes.csv', buf.getvalue().rstrip('\n'))
    save(out / 'summary.json', summary)
    return summary


def native_snapshot(native, out, ids, original, provenance):
    """Use one atomic published CSV as the cut; obtain STOP ownership from just the committed rows."""
    experiment = read(native/'experiment.json')
    require(experiment['cohort_sha256'] == provenance['ids_txt_sha256'] and
            experiment['model_digest'] == provenance['model_digest'], 'different native cohort or VLM')
    with (native/'share/comparison_698.csv').open(newline='') as f:
        published = list(csv.DictReader(f))
    require([r['episode_id'] for r in published] == ids, 'native CSV selection mismatch')
    states = {r['episode_id']: r['rerun_outcome'] for r in published}
    require(set(states.values()) <= {'pending','agent_error','recovered','still_failed'}, 'unknown native state')
    scored = {i for i in ids if states[i] in ('recovered','still_failed')}
    rows = {}
    for path in sorted((native/'scores').glob('*/shard_*/episodes.jsonl')):
        manifest = worker_manifest(path.parent)
        if manifest is None:
            continue
        cfg = manifest['config']
        require(cfg['source_sha256'] == experiment['source_sha256'] and cfg['seed'] == provenance['seed'] and
                cfg['protocol_id'] == provenance['protocol'], f'{path}: wrong native reference')
        with path.open('rb') as f:
            for line in f:
                if not line.endswith(b'\n'):
                    break
                raw = json.loads(line); i = raw['episode_id']
                if i not in scored:
                    continue
                row = EpisodeRecord.from_row(raw)
                require(i not in rows and i in cfg['selected_episode_ids'] and row.target_category == original[i]['target']
                        and not row.agent_error and row.success == (states[i] == 'recovered'), f'{path}: mismatched row {i}')
                rows[i] = compact(row)
    require(rows.keys() == scored, 'native primary rows do not cover the snapshot')
    out.mkdir(parents=True, exist_ok=False)
    result = dict(kind='pre-fix native weights only, conditional on original 698 losses', source=experiment['source'],
                  snapshot_utc=datetime.now(timezone.utc).isoformat(), published_episodes=len(ids),
                  **paired(original, rows, ids))
    for state in ('pending','agent_error','recovered','still_failed'):
        group = [i for i in ids if states[i] == state]
        write_ids(out/(state+'_698_ids.txt'), group)
        result[state] = len(group)
    save(out/'summary.json', result)
    return result

