"""Detached workstation campaign. The user service runs the frozen control copy, not the editor checkout."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from sparx_agency.tasks.planning.objnav_benchmark.results_io import write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import vlm_sequence_runtime as rt
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import read, repair_tails, save
from sparx_agency.tasks.planning.objnav_benchmark_runtime.provenance import source_fingerprint
from sparx_agency.tasks.planning.objnav_benchmark_runtime.workstation_4090 import PROFILES

from . import full_val_records as records

GIB = 1024 ** 3
RUNTIME = rt.MP3D.parent


def now():
    return time.strftime('%FT%TZ', time.gmtime())


def event(root, kind, **fields):
    item = dict(utc=now(), event=kind, **fields)
    print(json.dumps(item), flush=True)
    with (root / 'events.jsonl').open('a') as f:
        f.write(json.dumps(item) + '\n')
        f.flush()
        os.fsync(f.fileno())


def status(root, phase, **fields):
    save(root / 'status.json', dict(utc=now(), phase=phase, pid=os.getpid(), planned=16780, **fields))


def repair(out, ds, spec, support):
    """After cgroup cleanup, repair only torn final appends or zero-score startup remnants."""
    pattern = records.worker_pattern(ds)
    repair_tails(out, pattern=pattern + '/episodes.jsonl')
    for worker in out.glob(pattern):
        if not worker.is_dir():
            continue
        scene = worker.parent.name if ds == 'mp3d' else worker.name
        records.require(scene in spec['manifest']['scene_counts'], f'foreign directory: {worker}')
        if not (worker / 'run.json').is_file():
            journal = worker / 'episodes.jsonl'
            records.require(not journal.exists() or journal.stat().st_size == 0, f'rows without config: {worker}')
            directory = support / 'aborted-startups'
            directory.mkdir(exist_ok=True)
            worker.rename(directory / f'{scene}-{worker.name}-{time.time_ns()}')
            event(support.parents[1], 'preserved empty startup', worker=str(worker))


def space(root):
    free = shutil.disk_usage(root).free
    if free < 16 * GIB:
        raise OSError(f'only {free / GIB:.1f} GiB free; preserving the filesystem and checkpoints')
    return round(free / GIB, 1)


def watch(root, ds, tag, out, support, proc, server, governor, jobs, attempt):
    total = records.SIZES[ds][0]
    done_before_arm = sum(records.SIZES[d][0] for d, t in records.ORDER[:records.ORDER.index((ds, tag))])
    last, since = -1, time.monotonic()
    while True:
        done = records.progress(out, ds)
        if done != last:
            last, since = done, time.monotonic()
        if time.monotonic() - since > 3600:
            raise RuntimeError(f'{out}: no scored episode for an hour')
        if server.poll() is not None or governor is not None and governor.poll() is not None:
            raise RuntimeError('private server or admission governor exited')
        model = rt.resident_gpu_model(tag, read(support / 'identity.json')['digest'])
        _, used, free = rt.memory()
        used_ram, ram_total = rt.ram_sample()
        if free < 600 or ram_total - used_ram < 2500:
            raise RuntimeError('critical host/GPU memory pressure: retry with fewer workers')
        status(root, 'running', arm=records.ORDER.index((ds, tag)) + 1, dataset=ds, model=tag,
               done=done, total=total, all_done=done_before_arm + done, attempt=attempt, workers_max=jobs,
               slots=rt.slots(tag), gpu_used_mib=used, disk_free_gib=space(root), resident=model['name'])
        try:
            code = proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            continue
        if code:
            raise RuntimeError(f'launcher exit {code}; see {out / "run.log"} and per-worker console logs')
        return


def execute(root, src, ds, tag, out, support, attempt, ceiling, spec):
    name = records.arm_name(ds, tag)
    answers = root / 'answers' / name
    env = rt.environment(src, tag, answers)
    env.update(HABITAT_VRAM_MIB=str(PROFILES[ds].renderer_mib), OBJNAV_DURABLE_RECORDINGS='1',
               PYTHONUNBUFFERED='1', MAGNUM_LOG='quiet', HABITAT_SIM_LOG='quiet')
    space(root)
    with ExitStack() as stack:
        ollog = stack.enter_context((support / 'ollama.log').open('ab', buffering=0))
        server = stack.enter_context(rt.private_server(src, tag, env, ollog))
        digest = rt.tag_digest(tag)
        records.freeze(support / 'identity.json', dict(tag=tag, digest=digest))
        probe = rt.warm_admission(src, tag, digest, env, profile=PROFILES[ds])
        jobs = min(probe['admitted_jobs'], ceiling)
        save(support / f'admission-{attempt:03d}.json', dict(probe, jobs=jobs))
        event(root, 'admitted', stage=name, attempt=attempt, jobs=jobs, slots=rt.slots(tag), peak_mib=probe['peak_used_mib'])
        env['HABITAT_RENDERERS'] = str(jobs)
        jobsfile = support / 'jobs'
        write_atomically(jobsfile, str(jobs))
        plan = out / 'gpu_plan.json'
        if plan.exists():
            env['GPU_PLAN_REPLAY'] = str(plan)
        cmd = [str(src / RUNTIME / ds / 'run_benchmark.sh'), '--version', 'v1', '--agent', 'rpt', '--perception',
               'ground-truth', '--full-records', '--record-log-only', '--jobs', str(jobs), '--stall-minutes', '30',
               '--output', str(out)]
        if ds == 'mp3d':
            cmd += ['--shard-episodes', '20', '--llm-servers', '1', '--jobs-file', str(jobsfile)]
        log = stack.enter_context((support / 'launcher.log').open('ab', buffering=0))
        kwargs = dict(cwd=src, env=env, stdout=log, stderr=subprocess.STDOUT)
        with rt.managed([*cmd, '--preflight'], **kwargs) as pre:
            if pre.wait(timeout=600):
                raise RuntimeError(f'dataset preflight refused: {out / "preflight.json"}')
        cfg = read(out / 'preflight.json')['configuration']
        records.check_config(cfg, ds, tag, digest, answers)
        records.require((cfg['dataset']['episode_count'], cfg['dataset']['scene_count']) == records.SIZES[ds],
                        'preflight selected a different release')
        repair(out, ds, spec, support)
        env['GPU_PLAN_REPLAY'] = str(plan)
        governor = None
        if ds == 'mp3d':
            gov = [str(rt.HAB), '-u', '-m', 'sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.jobs_governor',
                   '--jobs-file', str(jobsfile), '--ceiling', str(jobs), '--log', str(support / 'governor.csv')]
            governor = stack.enter_context(rt.managed(gov, **kwargs))
        proc = stack.enter_context(rt.managed(cmd, **kwargs))
        watch(root, ds, tag, out, support, proc, server, governor, jobs, attempt)


def stage(root, src, ds, tag, spec, experiment):
    name = records.arm_name(ds, tag)
    out, support, answers = root / name, root / 'support' / name, root / 'answers' / name
    out.mkdir(exist_ok=True)
    support.mkdir(exist_ok=True, parents=True)
    if not (out / 'stage.json').exists():
        records.require(not any(out.iterdir()) and not answers.exists(), f'refusing unowned output: {out}')
    records.freeze(out / 'stage.json', dict(dataset=ds, tag=tag, commit=experiment['commit'],
                   source_sha256=experiment['source_sha256'], manifest=experiment['models'][tag], answers=str(answers)))

    def verified():
        if not (support / 'identity.json').exists():
            return None
        return records.verify(out, ds, tag, read(support / 'identity.json')['digest'], answers, spec,
                              experiment['source_sha256'])

    result = verified()
    if result is None:
        records.require(not (out / 'verified.json').exists(), f'previously verified stage lost rows: {name}')
        attempt_file = support / 'attempt.json'
        prior = read(attempt_file) if attempt_file.exists() else {}
        attempt = prior.get('number', 0) + 1
        count = records.progress(out, ds)
        probe = support / ('admission-%03d.json' % (attempt - 1))
        ceiling = read(probe)['jobs'] if probe.exists() else prior.get('ceiling', 24)
        if prior and (count <= prior['initial_done'] or prior.get('pressure')):
            ceiling = max(1, ceiling - 1)
        start = dict(number=attempt, initial_done=count, ceiling=ceiling)
        save(attempt_file, start)
        status(root, 'preflight', dataset=ds, model=tag, stage=name, attempt=attempt, done=count)
        event(root, 'start' if attempt == 1 else 'resume', stage=name, **start)
        try:
            execute(root, src, ds, tag, out, support, attempt, ceiling, spec)
        except Exception as exc:
            save(attempt_file, dict(start, error=str(exc), pressure='memory' in str(exc).lower()))
            raise
        result = verified()
    if not isinstance(result, dict):
        raise RuntimeError(f'incomplete stage after launcher exit: {name}')
    save(out / 'verified.json', result)
    event(root, 'verified', stage=name, **result)
    return result


def run(root):
    src = root / 'source'
    records.require(rt.__file__ is not None and Path(rt.__file__).resolve().is_relative_to(src),
                    'not using the pinned checkout')
    records.require(not subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', 'sparx_agency/core'], cwd=src).returncode,
                    'navigation policy differs from the pinned revision')
    status(root, 'checking inputs')
    experiment = dict(commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=src, text=True).strip(),
                      source_sha256=source_fingerprint(src / 'sparx_agency'), order=[list(x) for x in records.ORDER],
                      models={tag: rt.manifest_sha256(tag) for tag in records.TAGS}, binary=str(rt.BIN),
                      ollama='0.40.18', port=rt.PORT, seed=17, policy='rpt/anchor/rigid', perception='ground-truth',
                      video=False, mp3d_shard_size=20, episodes=16780)
    records.freeze(root / 'experiment.json', experiment)
    specs = {ds: records.split_spec(ds) for ds in records.SIZES}
    for ds, value in specs.items():
        records.freeze(root / f'{ds}-v1-val.json', value)
    rows = []
    for ds, tag in records.ORDER:
        rows.append(stage(root, src, ds, tag, specs[ds], experiment))
        save(root / 'results.json', dict(complete=len(rows) == len(records.ORDER), arms=rows))
    save(root / 'complete.json', dict(utc=now(), episodes=sum(x['episodes'] for x in rows), arms=len(rows)))
    status(root, 'complete', all_done=16780, arms=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root.resolve()
    with (root / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(root)
        except Exception as exc:
            traceback.print_exc()
            blocked = isinstance(exc, records.IntegrityError)
            previous = read(root / 'status.json') if (root / 'status.json').exists() else {}
            details = {k: previous[k] for k in ('dataset', 'model', 'stage', 'attempt', 'done') if k in previous}
            status(root, 'blocked: integrity' if blocked else 'retry pending', error=str(exc), **details)
            event(root, 'integrity refusal' if blocked else 'restart from journals', error=str(exc), **details)
            return 78 if blocked else 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
