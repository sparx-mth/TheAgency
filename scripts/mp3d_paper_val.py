"""Run the two audited detector presets on the official MP3D validation split, in order."""
import fcntl
import os
import shutil
import subprocess
import sys
import time
import traceback
from contextlib import ExitStack
from pathlib import Path

from sparx_agency.tasks.planning.objnav_benchmark.results_io import write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime import full_val_records as records
from sparx_agency.tasks.planning.objnav_benchmark_runtime.full_val_weekend import event, repair, space
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import vlm_sequence_runtime as rt
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import read, save
from sparx_agency.tasks.planning.objnav_benchmark_runtime.provenance import source_fingerprint
from sparx_agency.tasks.planning.objnav_benchmark_runtime.workstation_4090 import require_idle_ports

SOURCE = 'e226a1d5ecd976508a195f15a885e0a4696e2a95'
HISTORY = '2416841ebaba254abfcaa7ec316091f6dd39e6f3'
MODEL = 'qwen3-vl:8b-instruct'
DIGEST = '70e58e37beb15464e19aa903dedb2cba828b89c0fb186f75ff2738c7347b96eb'
ARMS = ('ascent', 'pigeon')
REPORT = Path(__file__).with_name('mp3d_paper_report.py')


def status(root, state, **data):
    save(root / 'status.json', dict(utc=time.strftime('%FT%TZ', time.gmtime()), state=state, **data))


def environment(src, arm):
    env = rt.environment(src, MODEL, '')
    env.pop('LLM_ANSWERS_RECORD', None)  # Recording caches same-arm answers; reproduce the live pilot.
    env.update(PERCEPTION='service', SEGMENTATION='1', DETECTOR_PORT=str(18193 + ARMS.index(arm)),
               SEGMENTER_PORT='18196', SEGMENTER_DEVICE='cpu', SEGMENTER_THREADS='4', DETECTOR_THREADS='3',
               GPU_PLAN_LLM='gpu', GPU_PLAN_YOLO='gpu', GPU_PLAN_HABITAT='gpu', YOLO_VRAM_MIB='3500',
               HABITAT_VRAM_MIB='1250', LLM_REASONING_MODEL=MODEL, LLM_KEEP_ALIVE='20m',
               LLM_TIMEOUT_S='180', OLLAMA_CONTEXT_LENGTH='8192', LLM_NUM_CTX='8192',
               OLLAMA_NOPRUNE='1', TOKENIZERS_PARALLELISM='false',
               OPENCV_FOR_THREADS_NUM='1', NUMEXPR_NUM_THREADS='1', PYTHONUNBUFFERED='1',
               OBJNAV_DURABLE_RECORDINGS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    return env


def room_mib():
    """Use the tighter of host availability and this unit's hard memory limit."""
    used, total = rt.ram_sample()
    available = total - used
    cgroup = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().split('0::')[-1].strip().lstrip('/')
    if (cgroup / 'memory.max').is_file():
        limit = (cgroup / 'memory.max').read_text().strip()
        if limit != 'max':
            available = min(available, (int(limit) - int((cgroup / 'memory.current').read_text())) / 2**20)
    return int(available)


def run_arm(root, arm, spec):
    src, out, support = root / 'source', root / arm, root / 'support' / arm
    support.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=True)
    complete = out / 'campaign_summary.json'
    if complete.exists() and read(complete)['complete']:
        return  # The caller still verifies every primary journal before advancing.
    repair(out, 'mp3d', spec, support)
    count = records.progress(out, 'mp3d')
    history = support / 'attempt.json'
    prior = read(history) if history.exists() else {}
    attempt = prior.get('number', 0) + 1
    ceiling = prior.get('ceiling', 6)
    if prior and (count <= prior['initial_done'] or prior.get('pressure')):
        ceiling = max(1, ceiling - 1)
    info = dict(number=attempt, initial_done=count, ceiling=ceiling)
    save(history, info)
    logs = support / f'attempt-{attempt:04d}'
    logs.mkdir()
    for name in ('detector.log', 'segmenter.log', 'preflight.json', 'utilization.csv', 'source-changes.diff'):
        if (out / name).is_file():  # These stock launcher files are overwritten, unlike the shard consoles.
            shutil.copy2(out / name, logs / ('before-restart-' + name))
    status(root, 'starting', arm=arm, done=count, attempt=attempt)
    event(root, 'start arm', arm=arm, **info)
    env = environment(src, arm)
    require_idle_ports((int(env['DETECTOR_PORT']), int(env['SEGMENTER_PORT'])))
    space(root)
    with ExitStack() as stack:
        log = stack.enter_context((logs / 'launcher.log').open('ab', buffering=0))
        ollog = stack.enter_context((logs / 'ollama.log').open('ab', buffering=0))
        server = stack.enter_context(rt.private_server(src, MODEL, env, ollog))
        records.require(rt.tag_digest(MODEL) == DIGEST, 'served VLM differs from pilot/GT')
        # Exercise both image slots before admitting models/renderers. The stock pool also gates each launch.
        probe = rt.warm_admission(src, MODEL, DIGEST, env)
        jobs = min(ceiling, probe['admitted_jobs'], (probe['min_free_mib'] - 3500 - 2048) // 1250,
                   (room_mib() - 12 * 1024) // (6 * 1024))
        if jobs < 1:
            raise RuntimeError('not enough headroom for one detector and renderer')
        save(logs / 'admission.json', dict(probe, worker_cap=jobs))
        jobsfile = support / 'jobs'
        write_atomically(jobsfile, str(jobs))
        env['HABITAT_RENDERERS'] = str(jobs)
        if (out / 'gpu_plan.json').is_file():
            env['GPU_PLAN_REPLAY'] = str(out / 'gpu_plan.json')
        command = ['bash', str(src / rt.MP3D / 'run_benchmark.sh'), '--version', 'v1', '--agent', 'rpt',
                   '--perception', 'service', '--preset', arm, '--allow-shared-gpu', '--llm-servers', '1',
                   '--full-records', '--record-log-only', '--jobs', str(jobs), '--shard-episodes', '20',
                   '--jobs-file', str(jobsfile), '--stall-minutes', '30', '--output', str(out)]
        save(logs / 'invocation.json', dict(argv=command, env=env))
        launch_time = time.time()
        proc = stack.enter_context(rt.managed(command, cwd=src, env=env, stdout=log, stderr=subprocess.STDOUT))
        since, previous = time.monotonic(), count
        while proc.poll() is None:
            done = records.progress(out, 'mp3d')
            if done != previous:
                previous, since = done, time.monotonic()
            if server.poll() is not None or time.monotonic() - since > 3600:
                raise RuntimeError('lost the private server or no episode checkpoint for one hour')
            started = out / 'started_utc.txt'
            # A resumed output contains the previous startup marker until this launch finishes preflight.
            if started.is_file() and started.stat().st_mtime >= launch_time and not complete.is_file():
                for port in (env['DETECTOR_PORT'], env['SEGMENTER_PORT']):
                    if not rt.api('/health', port=int(port)).get('ok'):
                        raise RuntimeError(f'unhealthy service on {port}')
            _, used, free = rt.memory()
            ram, disk = room_mib(), space(root)
            if free < 768 or ram < 2500:
                save(history, dict(info, pressure=True))
                raise RuntimeError('critical memory pressure: resume with fewer workers')
            # Do not throttle compute merely because the GPU is busy. Defer new workers under memory pressure.
            cap = 1 if ram < 10 * 1024 or free < 2500 else jobs
            if jobsfile.read_text().strip() != str(cap):
                write_atomically(jobsfile, str(cap))
            status(root, 'running', arm=arm, done=done, total=2195, all_done=done + 2195 * ARMS.index(arm),
                   attempt=attempt, worker_cap=cap, gpu_used_mib=used, available_ram_mib=ram, disk_free_gib=disk)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
        if proc.returncode:
            raise RuntimeError(f'{arm} exited {proc.returncode}; see {logs} and {out}')


def main(root):
    src = root / 'source'
    records.require(Path(rt.__file__).resolve().is_relative_to(src), 'PYTHONPATH does not name frozen source')
    git = ['git', '-C', str(src)]
    records.require(subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip() == SOURCE and
                    not subprocess.check_output([*git, 'status', '--porcelain', '--', 'sparx_agency']), 'source drift')
    spec = records.split_spec('mp3d')
    records.freeze(root / 'mp3d-v1-val.json', spec)
    records.freeze(root / 'experiment.json', dict(source=SOURCE, source_sha256=source_fingerprint(), gt=HISTORY,
                   arms=list(ARMS), model=MODEL, model_digest=DIGEST, manifest_sha256=rt.manifest_sha256(MODEL),
                   protocol='mp3d-objectnav-v1-val/2', seed=17, episodes=2195, shard_size=20, video=False))
    for arm in ARMS:
        run_arm(root, arm, spec)
        status(root, 'verifying', arm=arm, total=2195)
        rc = subprocess.run([sys.executable, str(REPORT), 'verify', str(root), arm]).returncode
        records.require(rc != 78, f'integrity refusal for {arm}; see supervisor.log')
        if rc:
            raise RuntimeError(f'audit exit {rc} for {arm}')
    status(root, 'publishing', all_done=4390)
    subprocess.run([sys.executable, str(REPORT), 'publish', str(root)], check=True)
    status(root, 'complete', all_done=4390)


if __name__ == '__main__':
    root = Path(sys.argv[1]).resolve()
    with (root / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            main(root)
        except Exception as exc:
            traceback.print_exc()
            state = 'blocked: integrity' if isinstance(exc, records.IntegrityError) else 'retry pending'
            status(root, state, error=str(exc))
            event(root, state, error=str(exc))
            sys.exit(78 if isinstance(exc, records.IntegrityError) else 1)
