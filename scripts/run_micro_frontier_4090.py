#!/usr/bin/env python3
"""Run from the merged TheAgency checkout: python3 scripts/run_micro_frontier_4090.py

Repeat to resume. --check validates the dataset and CLI without starting inference.
--report regenerates the report offline. --jobs N caps concurrency (default 6).
Uses the office objnav-habitat environment, MP3D assets and private Ollama 0.40.18.
"""
import argparse
import csv
import fcntl
import io
import os
from pathlib import Path
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = Path(__file__).resolve()
def repository() -> Path:
    for path in (*HERE.parents, Path.cwd(), Path.home()/'GIT/TheAgency'):
        if (path/'sparx_agency/tasks/planning/objnav_benchmark_runtime').is_dir():
            return path
    raise SystemExit('Run from the TheAgency integration/objectnav-nadav checkout.')


REPO = repository()
HAB = Path.home()/'miniconda3/envs/objnav-habitat/bin/python'
if __name__ == '__main__' and HAB.is_file() and Path(sys.executable) != HAB:
    os.execv(HAB, [str(HAB), '-u', str(HERE), *sys.argv[1:]])
sys.path.insert(0, str(REPO))
import numpy as np
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import micro_frontier_ab as ab
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.campaign import scene_command

rt = ab.rt
ROOT = REPO/'runs/mp3d_micro_frontier_gt500_cognav_4090'
MANIFEST = REPO/'runs/clustering_ablation_7blocks_gt/locked_500_episodes.json'
DATA = Path.home()/'datasets'
EPISODES = DATA/'objectnav/mp3d/v1/val'
SCENES = DATA/'scene_datasets'
MODEL = 'qwen3-vl:8b-instruct'
PARTITION = 'cognav_cc'
ARMS = ('off', 'on')


def freeze(path, obj):
    if path.exists():
        ab.require(ab.read(path) == obj, f'Changed inputs: {path}. Restore the original inputs to resume.')
    else:
        ab.save(path, obj)


def prepare() -> dict:
    source = ab.read(MANIFEST)
    ids = source['episode_ids']
    targets = {e['episode_id']: e['goal_category'] for e in source['episodes']}
    ab.require(len(ids) == len(set(ids)) == 500 and set(ids) == set(targets), 'Invalid 500-ID manifest')
    ds = ab.run.MP3DDataset(EPISODES, SCENES, ab.run.protocol_for('v1').with_split('val'))
    issues = ab.run.ground_truth_issues(ds, ids)
    ab.require(not issues, f'GT data: {issues}')
    grouped = defaultdict(list)
    for i in ids:
        ab.require(ds.episodes[i].category == targets[i], f'Unexpected target: {i}')
        grouped[i.split('/')[0]].append(i)
    ab.require(len(grouped) == 11 and len(set(targets.values())) == 21, 'Wrong coverage')
    plan = dict(source=ab.source_fingerprint(REPO/'sparx_agency'), manifest=ab.sha256_of(MANIFEST),
                scenes=dict(grouped), targets=targets, model=MODEL, partition=PARTITION, seed=17, map_size_m=160)
    freeze(ROOT/'experiment.json', plan)
    for arm in ARMS:
        freeze(ROOT/(arm+'.json'), {'map_size_m': 160.0, 'frontier_lifecycle': {
            'partition': PARTITION, ab.FLAG: arm == 'on'}})
    print('Verified MP3D GT: 500 starts x OFF/ON, 11 scenes, 21 categories.', flush=True)
    return plan


def command(arm, scene, ids):
    dest = ROOT/arm/scene
    extra = ['--seed','17','--agent','rpt','--perception','ground-truth','--validate-starts',
             '--allow-shared-gpu','--record-log-only','--policy-config',str(ROOT/(arm+'.json')),
             '--clustering-block',PARTITION]
    if (dest/'run.json').exists():
        extra.append('--resume')
    return scene_command(scene, dest, version='v1', episodes_dir=EPISODES, scenes_dir=SCENES,
                         episode_ids=ids, extra=extra)


def load(plan, arm, scene, digest):
    directory = ROOT/arm/scene
    ids = plan['scenes'][scene]
    meta = ab.read(directory/'run.json')
    cfg = meta['config']
    method = cfg['method']
    ab.require(meta['finished_utc'] and meta['n_episodes'] == len(ids) == ab.read(directory/'summary.json')['overall']['n_episodes']
               and cfg['selected_episode_ids'] == cfg['episode_ids'] == ids and cfg['source_sha256'] == plan['source']
               and cfg['starts_validated'] and not cfg['excluded_unreachable_episode_ids'] and cfg['seed'] == 17
               and cfg['renderer'].startswith('cuda') and cfg['perception'] == method['perception'] == 'ground-truth'
               and method['ground_truth_semantics'] and method['segmentation']['enabled'] and method['pipeline_variant'] == 'rpt'
               and method['llm_identity']['model'] == MODEL and method['llm_identity']['digest'] == digest
               and method['llm']['seed'] == 17 and method['llm']['temperature'] == 0 and not method.get('llm_answers'),
               f'Incomplete or incompatible configuration: {directory}')
    for policy in (method, cfg['policy']):
        ab.require(policy['adaptation']['map_size_m'] == 160, 'Wrong map size')
        for life in (policy['adaptation']['frontier_lifecycle'], policy['frontier_search']['lifecycle']):
            ab.require(life['partition'] == PARTITION and life.pop(ab.FLAG) is (arm == 'on'), 'Wrong treatment')
    rows = {}
    for _, r in ab.read_episode_rows(directory/'episodes.jsonl'):
        i = r.episode_id
        ab.require(i in ids and i not in rows and r.scene_id == scene and r.target_category == plan['targets'][i]
                   and r.distance_to_goal_m is not None and np.isfinite([r.distance_to_goal_m, r.spl, r.soft_spl]).all()
                   and not r.agent_error and r.termination != 'agent_error', f'Invalid episode {arm}/{i}')
        p = r.agent_info['policy']
        gaps = p.get('frontier_gaps')
        ab.require((gaps is not None) == (arm == 'on'), f'Wrong probe: {arm}/{i}')
        calls = p['frontier_search']['calls']
        failed = p['exploration_fallback']['stats'].get('frontier_vlm_failures', 0)
        ab.require(not failed or failed < calls, f'VLM failed: {arm}/{i}')
        rows[i] = dict(success=r.success, spl=r.spl, soft_spl=r.soft_spl, steps=r.steps, path_m=r.path_length_m,
                       distance_to_goal_m=r.distance_to_goal_m, stop_called=r.stop_called, calls=calls, failed_calls=failed,
                       probed=(gaps or {}).get('probed', 0), gaps=(gaps or {}).get('gaps', 0),
                       start=ab.recorded_start(directory, i, scene, r.target_category), start_m=r.start_distance_to_goal_m)
    ab.require(set(rows) == set(ids), f'Missing episodes: {directory}')
    return cfg, rows


def evaluate(rows, ids):
    off, on = rows['off'], rows['on']
    stats = ab.paired(off, on, ids)
    delta = np.array([on[i]['spl'] - off[i]['spl'] for i in ids])
    ab.require(np.isfinite(delta).all(), 'Invalid SPL')
    rng = np.random.default_rng(17)
    extreme = 0
    for _ in range(100):
        signed = rng.choice([-1, 1], size=(1000, len(ids))) * delta
        extreme += int(np.count_nonzero(abs(signed.sum(axis=1)) >= abs(delta.sum()) - 1e-12))
    stats['spl_permutation_p'] = (extreme+1)/100001
    return stats


def report(plan, digest):
    rows = {a: {} for a in ARMS}
    for scene in plan['scenes']:
        base, off = load(plan, 'off', scene, digest)
        other, on = load(plan, 'on', scene, digest)
        ab.require(base == other, f'Non-treatment configuration drift: {scene}')
        rows['off'].update(off)
        rows['on'].update(on)
    ids = sorted(str(i) for i in plan['targets'])
    ab.require(len(ids) == 500 and all(set(x) == set(ids) for x in rows.values()), 'Need 500 matched starts')
    ab.require(sum(r['probed'] for r in rows['on'].values()) > 0, 'Pruning did not run')
    csv_out = io.StringIO()
    writer = csv.writer(csv_out, lineterminator='\n')
    keys = [k for k in rows['off'][ids[0]] if k != 'start']
    writer.writerow(['episode_id','target',*(a+'_'+k for a in ARMS for k in keys)])
    for i in ids:
        x,y = (rows[a][i] for a in ARMS)
        ab.check_pose(x['start'], y['start'])
        ab.require(abs(x['start_m']-y['start_m']) < 1e-4, f'Start distance mismatch: {i}')
        writer.writerow([i,plan['targets'][i],*(rows[a][i][k] for a in ARMS for k in keys)])
    stats = evaluate(rows, ids)
    summary = {a: ab.arm_summary(rows[a], ids) for a in ARMS}
    for a in ARMS:
        vals = list(rows[a].values())
        for k in ('success','calls','failed_calls','gaps','probed'):
            summary[a][k] = sum(r[k] for r in vals)
        summary[a]['mean_calls'] = summary[a]['calls']/len(ids)
        summary[a]['mean_path_m'] = sum(r['path_m'] for r in vals)/len(ids)
        ab.require(summary[a]['calls'] > 0, 'No VLM calls')
    lines = ['# MP3D GT: micro-frontier pruning — 500 matched starts', '',
             f'{MODEL}, {PARTITION}, seed 17. Primary endpoint: SPL. Secondary: SR. ON minus OFF.',
             '', '|Metric|OFF|ON|Delta|','|---|---:|---:|---:|']
    for k in summary['off']:
        x,y = (summary[a][k] for a in ARMS)
        lines.append(f'|{k}|{x:.4f}|{y:.4f}|{y-x:+.4f}|')
    lines += ['', 'Rates in table are fractions. Paired bootstrap 95% intervals (10,000 draws):']
    for k, test, p in [('spl','paired permutation (100,000 draws)','spl_permutation_p'), ('sr','exact McNemar','mcnemar_p')]:
        low,high = stats[k+'_ci']
        lines.append(f"- Δ{k.upper()}: {100*stats[k+'_diff']:+.2f} pp [{100*low:+.2f}, {100*high:+.2f}], {test} p={stats[p]:.5g}")
    lines += [f"- Gained {len(stats['to_success'])}, lost {len(stats['to_failure'])}.", '',
              '|Scene|Pairs|ΔSR (pp)|ΔSPL (pp)|','|---|---:|---:|---:|']
    for scene, subset in plan['scenes'].items():
        x,y = (ab.arm_summary(rows[a],subset) for a in ARMS)
        lines.append(f"|{scene}|{len(subset)}|{100*(y['sr']-x['sr']):+.2f}|{100*(y['spl']-x['spl']):+.2f}|")
    benefit = stats['spl_permutation_p'] < .05 and stats['spl_ci'][0] > 0 and stats['spl_diff'] >= .01
    safe = stats['sr_diff'] >= 0 and summary['on']['wrong_stops'] <= summary['off']['wrong_stops']
    verdict = ('Test with ASCENT before enabling: SPL improved by at least 1 pp with no observed SR or wrong-stop regression.'
               if benefit and safe else 'Keep OFF: the SPL benefit or the SR / wrong-stop checks did not meet the adoption criteria.')
    if any(s['failed_calls'] for s in summary.values()):
        verdict = 'Review VLM failures before making a decision.'
    lines += ['', '## Recommendation', verdict, 'GT only. Episode-level inference conditional on these scenes; no proof of SR equivalence.']
    ab.write_atomically(ROOT/'episodes.csv', csv_out.getvalue().rstrip('\n'))
    ab.save(ROOT/'comparison.json', dict(arms=summary, paired=stats, recommendation=verdict, model_digest=digest))
    ab.write_atomically(ROOT/'comparison.md', '\n'.join(lines))
    print('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--report', action='store_true')
    parser.add_argument('--jobs', type=int, choices=range(1,7), default=6)
    args = parser.parse_args()
    if args.report or (not args.check and (ROOT/'comparison.md').exists()):
        return report(ab.read(ROOT/'experiment.json'), ab.read(ROOT/'model.json')['digest'])
    plan = prepare()
    tasks = [(arm, scene) for j,scene in enumerate(plan['scenes']) for arm in (ARMS if j%2==0 else ARMS[::-1])]
    for arm, scene in tasks:
        ab.run.parser().parse_args(command(arm,scene,plan['scenes'][scene])[3:])
    if args.check:
        print('Validated 22 worker commands. Office dependencies:', rt.HAB, rt.BIN, rt.STORE)
        return
    ab.require(HAB.is_file() and rt.BIN.is_file(), f'Office dependencies required: {HAB}, {rt.BIN}')
    env = rt.environment(REPO, MODEL, ROOT/'unused')
    env.pop('LLM_ANSWERS_RECORD', None)
    env.pop('LLM_ANSWERS_REPLAY', None)
    env.update(LLM_NUM_GPU='-1', OBJNAV_DURABLE_RECORDINGS='1', PYTHONHASHSEED='17')
    manifest = rt.manifest_sha256(MODEL)
    with (ROOT/'ollama.log').open('a') as log, rt.private_server(REPO, MODEL, env, log):
        digest = rt.tag_digest(MODEL)
        freeze(ROOT/'model.json', dict(digest=digest, manifest=manifest))
        admission = rt.warm_admission(REPO, MODEL, digest, env)
        jobs = min(args.jobs, int(admission['admitted_jobs']), int((admission['available_ram_mib']-8192)//7168))
        ab.require(jobs > 0, 'Insufficient free RAM for one worker')
        print(f'GPU verified. Running {jobs} workers. Output: {ROOT}', flush=True)

        def run_task(task):
            arm, scene = task
            if not (ROOT/arm/scene/'summary.json').exists():
                cmd = command(arm,scene,plan['scenes'][scene])
                with (ROOT/f'{arm}-{scene}.log').open('a') as stream:
                    subprocess.run(cmd, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
            load(plan,arm,scene,digest)
            print(f'Validated {arm} {scene}: {len(plan["scenes"][scene])} episodes', flush=True)

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = [pool.submit(run_task,t) for t in tasks]
            try:
                for future in as_completed(futures):
                    future.result()
            finally:
                for future in futures:
                    future.cancel()
    report(plan,digest)


if __name__ == '__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()


