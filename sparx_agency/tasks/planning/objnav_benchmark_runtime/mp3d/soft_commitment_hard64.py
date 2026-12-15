"""Matched baseline/rigid/soft study. Run with the Habitat interpreter; --report uses no GPU."""
import argparse
import csv
import fcntl
import io
import json
from pathlib import Path
import shutil
import statistics
import subprocess

from sparx_agency.tasks.planning.objnav_benchmark.results_io import write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import vlm_sequence_runtime as rt
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_commitment_study import (
    BEFORE, check_arm, freeze_working_python)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_paired import hard_selection
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.hard400_plan import REPO, checkout
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.hard400_run import WorkerGate
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.shard_pool import PoolJob, run_pool
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import read, repair_tails, save
from sparx_agency.tasks.planning.objnav_benchmark_runtime.provenance import source_fingerprint


TAG = 'qwen3-vl:8b-instruct'
RIGID = 'f8535f2b62344ebfcf0ffd908285a0f4326ad2ae'
ARMS = ('baseline', 'rigid', 'soft')
PROFILE = {'frontier_lifecycle': {'mode': 'anchor'}}
ROOT = REPO/'runs/mp3d_soft_commitment_hard64_qwen3vl8b_ideal_gt'
REFERENCE = rt.MP3D/'results/mp3d_route_commitment_hard64_3b_gpu_ideal_gt/episodes.csv'
SOFT_FIELDS = dict(discovery_range_m=2., challenge_range_m=3., challenge_interval_steps=4, challenge_margin=.20)


def freeze(root):
    with (REPO/REFERENCE).open() as f:
        targets = {r['episode_id']: r['target'] for r in csv.DictReader(f)}
    ids = list(targets)
    if len(ids) != 64 or ids != hard_selection():
        raise ValueError('published pairs do not match the fixed hard-64 selection')
    # Contiguous, scene-local shards: preserve seeding/order, avoid a long single-scene tail.
    shards = [ids[i:i+4] for i in range(0, 64, 4)]
    if any(len({i.split('/')[0] for i in s}) != 1 for s in shards):
        raise ValueError('mixed scene shard')
    fixed = dict(ids=ids, targets=targets, shards=shards, seed=17, manifest=rt.manifest_sha256(TAG),
                 llm=dict(model=TAG, reasoning_model=TAG, base_url=rt.URL, seed=17, temperature=0.,
                          num_ctx=4096, max_tokens=32, num_batch=256))
    path = root/'experiment.json'
    if path.exists():
        spec = read(path)
        if any(spec[k] != v for k, v in fixed.items()) or read(root/'anchor.json') != PROFILE:
            raise ValueError('changed experiment inputs; use a new run root')
    else:
        if any(p.name != 'study.lock' for p in root.iterdir()):
            raise ValueError('refusing to adopt unowned output')
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
        revisions = dict(baseline=BEFORE, rigid=RIGID, soft=head)
        for arm, revision in revisions.items():
            (freeze_working_python if arm == 'soft' else checkout)(REPO, root/('src-'+arm), revision)
        spec = dict(fixed, revisions=revisions, sources={a: source_fingerprint(root/('src-'+a)/'sparx_agency') for a in ARMS})
        save(root/'anchor.json', PROFILE)
        save(path, spec)
    if (spec['revisions']['baseline'] != BEFORE or spec['revisions']['rigid'] != RIGID or
            any(source_fingerprint(root/('src-'+a)/'sparx_agency') != spec['sources'][a] for a in ARMS)):
        raise ValueError('foreign or changed policy snapshot')
    return spec


def directory(root, arm, ids, j):
    return root/arm/ids[0].split('/')[0]/f'shard_{j:02d}'


def measurements(row):
    policy = row['agent_info']['policy']
    calls = policy['frontier_search']['calls']
    failures = policy['exploration_fallback']['stats'].get('frontier_vlm_failures', 0)
    if calls and failures >= calls:
        raise ValueError('fallback-only VLM: '+row['episode_id'])
    return dict(SR=int(row['success']), SPL=row['spl'], steps=row['steps'], vlm_calls=calls, vlm_failures=failures,
                mid_route=policy['route_audit']['mid_route'], no_target=policy['route_audit']['no_target'],
                termination=row['termination'], error=row['agent_error'], dtg_m=row['distance_to_goal_m'],
                path_m=row['path_length_m'])


def totals(rows):
    n = len(rows)
    sr = sum(r['SR'] for r in rows)
    fail = [r['termination'] for r in rows if not r['SR']]
    counts = [fail.count(k) for k in ('step_limit', 'stop', 'agent_error')]
    if sr + sum(counts) != n:
        raise ValueError('unclassified termination')
    return [f'{sr}/{n} ({sr/n:.2%})', f"{statistics.fmean(r['SPL'] for r in rows):.4f}",
            f"{statistics.fmean(r['steps'] for r in rows):.2f}", sum(r['vlm_calls'] for r in rows),
            sum(r['mid_route'] for r in rows), *counts, sum(r['vlm_failures'] for r in rows)]


def comparable(cfg, arm, fingerprint):
    if cfg.pop('source_sha256') != fingerprint:
        raise ValueError(f'wrong source for {arm}')
    if arm == 'soft':
        for owner in ('method', 'policy'):
            for block in (cfg[owner]['frontier_search']['lifecycle'], cfg[owner]['adaptation']['frontier_lifecycle']):
                if {k: block.pop(k) for k in SOFT_FIELDS} != SOFT_FIELDS:
                    raise ValueError('soft treatment configuration changed')
    return cfg


def report(root, spec):
    n = spec.get('episode_count', 64)
    if (len(spec['ids']) != n or len(set(spec['ids'])) != n or
            [i for shard in spec['shards'] for i in shard] != spec['ids']):
        raise ValueError('incomplete or duplicate frozen cohort')
    admission = read(root/'admission.json')
    data = {a: {} for a in ARMS}
    for j, ids in enumerate(spec['shards']):
        control = None
        for arm in ARMS:
            dest = directory(root, arm, ids, j)
            if not (dest/'summary.json').is_file():
                raise ValueError(f'incomplete: {dest}')
            cfg = read(dest/'run.json')['config']
            check_arm(cfg, dict(spec, ids=ids, admission=admission, ideal_gt={}), llm_fields=spec['llm'])
            cfg = comparable(cfg, arm, spec['sources'][arm])
            if control is not None and cfg != control:
                raise ValueError(f'non-treatment config differs in {dest}: {[k for k in cfg if cfg[k] != control.get(k)]}')
            control = cfg
            with (dest/'episodes.jsonl').open() as f:
                got = []
                for line in f:
                    row = json.loads(line); i = row['episode_id']
                    if i in data[arm] or row['target_category'] != spec['targets'][i]:
                        raise ValueError('duplicate or foreign pair: '+i)
                    data[arm][i] = measurements(row); got.append(i)
            if got != ids:
                raise ValueError(f'missing or reordered starts: {dest}')
    table = [f"# MP3D {spec.get('cohort_name', 'hard-64')}: controlled frontier commitment", '',
             f'Ideal GT boxes and masks, seed 17, `{TAG}`, RTX 4090. All rows as run; agent errors count as failures.', '',
             '| Arm | SR | Mean SPL | Mean actions | VLM calls | Mid-route RPT* replans | Timeouts | Failed STOPs | Errors | VLM failures |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        rows = list(data[arm].values())
        if len(rows) != n or not sum(r['vlm_calls'] for r in rows):
            raise ValueError('incomplete or no measured VLM requests: '+arm)
        table.append('| '+' | '.join(map(str, [arm, *totals(rows)]))+' |')
    pairs = [dict(episode_id=i, target=spec['targets'][i], **{a+'_'+k: v for a in ARMS for k,v in data[a][i].items()})
             for i in spec['ids']]
    out = io.StringIO(); writer = csv.DictWriter(out, list(pairs[0]), lineterminator='\n')
    writer.writeheader(); writer.writerows(pairs)
    write_atomically(root/'episodes.csv', out.getvalue())
    write_atomically(root/'comparison.md', '\n'.join(table)+'\n')
    print('\n'.join(table), flush=True)


def environment(src):
    env = rt.environment(src, TAG, src/'unused')
    env.pop('LLM_ANSWERS_RECORD')
    return dict(env, LLAMA_ARG_CACHE_RAM='0', PYTHONDONTWRITEBYTECODE='1', MAGNUM_LOG='quiet', HABITAT_SIM_LOG='quiet')


def evaluate(root, spec):
    src = root/'src-soft'
    worker = src/rt.MP3D/'frontier_commitment_study.py'
    jobs = []
    for arm in ARMS:
        repair_tails(root/arm)
    for j, ids in enumerate(spec['shards']):
        for arm in ARMS[j%3:] + ARMS[:j%3]:
            dest = directory(root, arm, ids, j)
            if not (dest/'summary.json').is_file():
                jobs.append(PoolJob(f'{arm}/{j}', [str(rt.HAB), str(worker), str(root), '--gpu-shard', arm, str(j)],
                                    dest.with_suffix('.log'), {'OBJNAV_REPO': str(root/('src-'+arm))}, dest))
    if jobs:
        with (root/'ollama.log').open('ab', buffering=0) as log, rt.private_server(src, TAG, environment(src), log) as server:
            digest = rt.tag_digest(TAG)
            if digest != spec.get('served_digest', digest):
                raise ValueError('served model differs from the original cohort')
            previous = root/'admission.json'
            if previous.exists() and read(previous)['model']['digest'] != digest:
                raise ValueError('different served model on resume')
            probe = rt.warm_admission(src, TAG, digest, environment(src)); save(previous, probe)
            def start(argv, *, env, **kwargs):
                tree = Path(env['OBJNAV_REPO'])
                return subprocess.Popen(argv, cwd=tree, env=environment(tree), **kwargs)
            def limit():
                if server.poll() is not None or shutil.disk_usage(root).free < 10*1024**3:
                    raise RuntimeError('private server stopped or disk reserve reached')
                return probe['admitted_jobs']
            def ended(job, code):
                if code or not (job.directory/'summary.json').is_file():
                    raise RuntimeError(f'{job.key} failed: {job.log_path}')
                rt.resident_gpu_model(TAG, digest)
            run_pool(jobs, cap=limit, popen=start, on_exit=ended, stall_s=1800, poll_s=2,
                     gate=WorkerGate(rt.PROFILE.renderer_mib, rt.CAP, spacing_s=3), log=lambda s: print(s, flush=True))
    report(root, spec)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--report', action='store_true')
    args = p.parse_args(); root = args.root.expanduser().resolve()
    if args.report:
        report(root, read(root/'experiment.json'))
    else:
        root.mkdir(parents=True, exist_ok=True)
        with (root/'study.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            evaluate(root, freeze(root))


