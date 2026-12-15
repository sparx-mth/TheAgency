"""A single-source, live-VLM paired test of micro-frontier pruning on MP3D v1 val."""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import csv
import io
from pathlib import Path
from statistics import mean
import subprocess

from sparx_agency.core.common.file_digest import sha256_of
from sparx_agency.tasks.planning.objnav_benchmark.results_io import read_episode_rows, write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import run, vlm_sequence_runtime as rt
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import (
    read, recorded_start, require, save)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_commitment_study import freeze_working_python
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_hard64_runtime import admit_service, run_scene
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_diagnostics import check_pose
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.single_storey_report import arm_summary, paired
from sparx_agency.tasks.planning.objnav_benchmark_runtime.provenance import select_episodes, source_fingerprint


SEED, COUNT, MODEL = 17, 50, 'qwen2.5vl:3b'
FLAG = 'micro_frontier_pruning'
PROFILES = {'off': {FLAG: False}, 'on': {FLAG: True}}
ARMS = tuple(PROFILES)


def cohort():
    """Sample without replacement before inference. Sort only to reuse each scene's renderer."""
    data = Path.home() / 'datasets'
    ds = run.MP3DDataset(data/'objectnav/mp3d/v1/val', data/'scene_datasets', run.protocol_for('v1').with_split('val'))
    ids: list[str] = sorted(select_episodes(ds.episode_ids(), limit=COUNT, shuffle_seed=SEED))
    issues = run.ground_truth_issues(ds, ids)
    require(len(ids) == len(set(ids)) == COUNT and not issues, f'Missing starts or semantic data: {issues}')
    starts = {}
    assets: set[Path] = {ds.semantic_scene_dataset_config()}
    for i in ids:
        ep = ds.episodes[i]
        starts[i] = dict(target=ep.category, xyz=list(ep.start_position), wxyz=list(ep.start_rotation_wxyz))
        assets.update(ds.semantic_assets(ep))
    return dict(episode_ids=ids, starts=starts, semantics={str(f): sha256_of(f) for f in sorted(assets)})


def prepare(root: Path):
    """Snapshot the integration tree including uncommitted changes, once, outside the checkout's package."""
    root.mkdir(parents=True, exist_ok=True)
    manifest, src = root/'experiment.json', root/'src-candidate'
    if manifest.exists():
        check_inputs(root, read(manifest))
        return
    require(not any((root/p).exists() for p in (*ARMS, 'src-candidate', 'admission.json')), 'Use a new run directory')
    repo = Path(__file__).resolve().parents[5]
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    selection = cohort()
    freeze_working_python(repo, src, head)
    for arm, profile in PROFILES.items():
        save(root/(arm + '.json'), {'frontier_lifecycle': profile})
    save(manifest, dict(**selection, head=head, source_sha256=source_fingerprint(src/'sparx_agency'),
                        seed=SEED, tag=MODEL, profiles=PROFILES, arm_sources=dict.fromkeys(ARMS, 'candidate')))
    print(f'Frozen {COUNT} starts and one working source tree based on {head[:8]}', flush=True)


def check_inputs(root, plan):
    require(plan['tag'] == MODEL and plan['seed'] == SEED and plan['profiles'] == PROFILES and
            plan['arm_sources'] == dict.fromkeys(ARMS, 'candidate'), 'Study design changed')
    require(source_fingerprint(root/'src-candidate'/'sparx_agency') == plan['source_sha256'], 'Frozen source changed')
    require(all(plan[k] == v for k, v in cohort().items()), 'Starts, targets or annotations changed')


def controls(cfg, arm, ids, source, digest):
    """Check both descriptions of the effective policy. Mask ONLY the treatment for equality."""
    cfg = deepcopy(cfg)
    method = cfg['method']
    require(cfg['selected_episode_ids'] == cfg['episode_ids'] == ids and cfg['seed'] == SEED and
            cfg['source_sha256'] == source and cfg['starts_validated'] and not cfg['excluded_unreachable_episode_ids']
            and cfg['split'] == 'val' and cfg['renderer'].startswith('software') and
            cfg['recording']['enabled'] and not cfg['recording']['video'], 'Wrong starts, renderer or source')
    require(cfg['perception'] == method['perception'] == 'ground-truth' and method['segmentation']['enabled']
            and method['ground_truth_semantics'] and not method['ground_truth_stairs']
            and all(method[k]['metadata']['backend'] == 'ground_truth' for k in ('detector', 'segmenter')),
            'Expected GT boxes and masks')
    require(method['pipeline_variant'] == 'rpt' and not method.get('llm_answers') and
            method['llm_identity']['model'] == MODEL and method['llm_identity']['digest'] == digest and digest
            and method['llm']['temperature'] == 0 and method['llm']['seed'] == SEED,
            'Expected the pinned live 3B frontier VLM')
    for policy in (method, cfg['policy']):
        for settings in (policy['adaptation']['frontier_lifecycle'], policy['frontier_search']['lifecycle']):
            require(settings.pop(FLAG) is PROFILES[arm][FLAG], f'Wrong pruning setting for {arm}')
    return cfg


def scene_rows(directory, arm, ids, plan, digest):
    meta = read(directory/'run.json')
    require(meta['finished_utc'] and meta['n_episodes'] == len(ids) == read(directory/'summary.json')['overall']['n_episodes'],
            f'Incomplete: {directory}')
    config = controls(meta['config'], arm, ids, plan['source_sha256'], digest)
    rows = {}
    for n, r in read_episode_rows(directory/'episodes.jsonl'):
        i = r.episode_id
        require(n <= len(ids) and ids[n-1] == i and i not in rows and r.scene_id == directory.name and
                r.target_category == plan['starts'][i]['target'] and not r.agent_error and r.termination != 'agent_error',
                f'Failed, mismatched or duplicate episode: {directory}/{i}')
        p = r.agent_info['policy']
        search, fallback = p['frontier_search'], p['exploration_fallback']['stats']
        gaps = p.get('frontier_gaps')
        require((gaps is not None) == PROFILES[arm][FLAG], f'Missing or unexpected probe for {arm}/{i}')
        failed = fallback.get('frontier_vlm_failures', 0)
        require(not failed or failed < search['calls'], f'No VLM response for {i}')
        require(r.distance_to_goal_m is not None, f'Nonfinite DTG: {i}')
        rows[i] = dict(success=r.success, spl=r.spl, soft_spl=r.soft_spl, distance_to_goal_m=r.distance_to_goal_m,
                       path_m=r.path_length_m, steps=r.steps, stop_called=r.stop_called, start_m=r.start_distance_to_goal_m,
                       calls=search['calls'], failed_calls=failed, nodes=search['counts']['nodes'],
                       gaps=gaps['gaps'] if gaps else 0, probed=gaps['probed'] if gaps else 0,
                       cells_settled=gaps['cells_settled'] if gaps else 0, fallback_failures=fallback['failures'],
                       start=recorded_start(directory, i, r.scene_id, r.target_category))
    require(list(rows) == ids, f'Missing results: {directory}')
    return config, rows


def summarize(rows, ids):
    result = arm_summary(rows, ids)
    result['successes'] = sum(rows[i]['success'] for i in ids)
    for field in ('calls', 'failed_calls', 'probed', 'gaps', 'cells_settled', 'fallback_failures'):
        result[field] = sum(rows[i][field] for i in ids)
    result['episodes_with_gaps'] = sum(rows[i]['gaps'] > 0 for i in ids)
    result['calls_per_100_actions'] = 100 * result['calls'] / sum(rows[i]['steps'] for i in ids)
    for field in ('path_m', 'calls', 'nodes'):
        result['mean_' + field] = mean(rows[i][field] for i in ids)
    require(result['calls'] > 0, 'No frontier VLM requests in arm')
    return result


def publish(root, plan, rows):
    ids = plan['episode_ids']
    require(len(set(ids)) == len(ids) == COUNT and all(list(rows[a]) == ids for a in ARMS), 'Not 50 matched pairs')
    result = {a: summarize(rows[a], ids) for a in ARMS}
    require(result['on']['probed'] > 0 and not result['off']['probed'], 'Pruning treatment did not execute')
    diff = paired(rows['off'], rows['on'], ids)
    table = io.StringIO()
    keys = [k for k in rows['off'][ids[0]] if k != 'start']
    writer = csv.writer(table, lineterminator='\n')
    writer.writerow(['episode_id', 'target', *(f'{a}_{k}' for k in keys for a in ARMS)])
    for i in ids:
        off, on = rows['off'][i], rows['on'][i]
        check_pose(off['start'], on['start'])
        require(abs(off['start_m'] - on['start_m']) < 1e-4, f'Start distance changed: {i}')
        writer.writerow([i, plan['starts'][i]['target'], *(rows[a][i][k] for k in keys for a in ARMS)])
    lines = ['# MP3D v1 val: micro-frontier pruning', '',
             f'{COUNT} paired starts, seed {SEED}, live `{MODEL}`, GT boxes and masks. Diagnostic subset, not full val.', '',
             '| Metric | OFF | ON | ON − OFF |', '|---|---:|---:|---:|']
    for k in ('successes', 'sr', 'spl', 'soft_spl', 'dtg_m', 'steps', 'mean_path_m', 'calls', 'mean_calls',
              'calls_per_100_actions', 'mean_nodes', 'wrong_stops', 'limits', 'failed_calls', 'fallback_failures',
              'episodes_with_gaps', 'probed', 'gaps', 'cells_settled'):
        x, y = result['off'][k], result['on'][k]
        fmt = 'd' if isinstance(x, int) and isinstance(y, int) else '.4f'
        lines.append(f'| {k} | {x:{fmt}} | {y:{fmt}} | {y-x:+{fmt}} |')
    lines += ['', f"{len(diff['to_success'])} gained, {len(diff['to_failure'])} lost; exact McNemar p={diff['mcnemar_p']:.4g}.",
              f"Paired bootstrap 95% intervals: ΔSR {diff['sr_ci']}, ΔSPL {diff['spl_ci']}.", '',
              'Calls are frontier VLM attempts excluding service probes. Gaps count per-action verdicts, not unique objects.',
              'SR and SPL are fractions. DTG and path length are in metres. Means include failures.']
    write_atomically(root/'episodes.csv', table.getvalue().rstrip())
    save(root/'comparison.json', dict(arms=result, paired=diff, source_sha256=plan['source_sha256']))
    write_atomically(root/'comparison.md', '\n'.join(lines))
    print('\n'.join(lines))


def study(root: Path, report_only=False):
    plan = read(root/'experiment.json')
    admission = None
    if not report_only:
        check_inputs(root, plan)
        admission = admit_service(root, MODEL, rt.PORT)
    digest = read(root/'admission.json')['model']['digest']
    scenes = defaultdict(list)
    for i in plan['episode_ids']:
        scenes[i.split('/')[0]].append(i)
    rows = {a: {} for a in ARMS}
    for index, (scene, ids) in enumerate(scenes.items()):
        # One worker at a time. Alternate which arm runs first to distribute warm-up and thermal effects.
        reference = None
        for a in ARMS if index % 2 == 0 else ARMS[::-1]:
            if admission is not None:
                run_scene(root, plan, a, scene, ids, admission)
            cfg, batch = scene_rows(root/a/scene, a, ids, plan, digest)
            require(reference is None or cfg == reference, f'{scene}: other settings changed between arms')
            reference = cfg
            rows[a].update(batch)
    publish(root, plan, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--prepare-only', action='store_true')
    group.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if args.prepare_only:
        prepare(args.root.resolve())
    else:
        study(args.root.resolve(), args.report_only)
