"""Full-split ObjectNav campaign at fb0536f3 on Habitat 0.3.1, resumable per shard.

Usage: copy this directory into a campaign root holding `source/`, a detached clone of fb0536f3,
then run <habitat-0.3.1 python> driver.py {mp3d,hm3d} {smoke,full} there.
Reuses scripts/run_mp3d_conversion.py's environment, preset and admission from the frozen
snapshot; only the Habitat interpreter differs (ascent_nav, habitat-sim/lab 0.3.1).
Every attempt reruns the same command on the same --output, which keeps finished shards.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError

CAMPAIGN = Path(__file__).resolve().parent
SRC = CAMPAIGN / 'source'
sys.path.insert(0, str(SRC))

from scripts import run_mp3d_conversion as conv  # noqa: E402
from sparx_agency.tasks.planning.objnav_benchmark_runtime.provenance import source_fingerprint  # noqa: E402

rt = conv.rt
HABITAT_031 = Path.home() / 'miniconda3/envs/ascent_nav/bin/python'
rt.HAB = HABITAT_031
# This host has no pinned ollama-0.40.18 runtime; the receipt records the version actually served.
rt.BIN = Path('/usr/local/bin/ollama')
OLLAMA_VERSION = '0.40.16'
REVISION = 'fb0536f3ea4199177fbef2256b076f1c6c711613'
MAX_ATTEMPTS = 6
JOB_CAP = 8
EXPECTED = {'mp3d': 2195, 'hm3d': 2000}
HM3D_SMOKE = ['--scene', '00800-TEEsavR23oF', '--limit', '2']
MP3D_SMOKE_IDS = ['2azQ1b91cZZ/000000', '2azQ1b91cZZ/000001']


def log(message):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), message, flush=True)


def write_status(root, **fields):
    path = root / 'status.json'
    status = json.loads(path.read_text()) if path.exists() else {}
    status.update(fields, updated=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    path.write_text(json.dumps(status, indent=2))


def habitat_versions():
    probe = 'import habitat_sim, habitat, sys; print(habitat_sim.__version__, habitat.__version__, sys.version.split()[0])'
    sim, lab, python = subprocess.check_output([str(HABITAT_031), '-c', probe], text=True,
                                               stderr=subprocess.DEVNULL).split()
    if (sim, lab) != ('0.3.1', '0.3.1'):
        raise SystemExit(f'Habitat must be 0.3.1, found sim {sim} lab {lab}')
    return dict(habitat_sim=sim, habitat_lab=lab, python=python, interpreter=str(HABITAT_031))


def benchmark_command(dataset, mode, root, jobs, attempt):
    if dataset == 'mp3d':
        args = type('Args', (), dict(block='cognav_cc', split='val'))()
        cmd = conv.command(root, SRC, args, MP3D_SMOKE_IDS if mode == 'smoke' else None, jobs)
    else:
        cmd = ['bash', str(SRC / rt.MP3D.parent / 'hm3d/run_benchmark.sh'), '--version', 'v1', '--agent', 'rpt',
               '--record-log-only', '--allow-shared-gpu']
        cmd += HM3D_SMOKE if mode == 'smoke' else ['--jobs', str(jobs), '--stall-minutes', '45']
        cmd += ['--output', str(root / 'run')]
    if attempt > 1:
        cmd += ['--resume-accepting-changes', 'gpu_plan']
    return cmd


def complete(dataset, mode, root):
    summary = root / 'run/campaign_summary.json'
    if mode == 'smoke':
        return any((root / 'run').rglob('episodes.jsonl'))
    if not summary.exists():
        return False
    report = json.loads(summary.read_text())
    return bool(report.get('complete')) and report.get('episodes') == EXPECTED[dataset]


def environment(dataset):
    env = conv.environment(SRC, 'val', 'native')
    env.update(MP3D_ASCENT_AGREEMENT='sink', MP3D_FOCUSED_RETRY='1',
               MP3D_SCENES_DIR=str(Path.home() / 'datasets/mp3d/scene_datasets'))
    if dataset == 'hm3d':
        # fb0536f3's preflight refuses ascent perception outside MP3D: HM3D runs its committed YOLO-World method.
        for key in ('MP3D_NATIVE_MOBILE_SAM', 'SEGMENTATION', 'DFINE_MODEL', 'OPEN_BACKEND', 'OPEN_MODEL', 'ASCENT_PY',
                    'DETECTOR_CONF', 'DFINE_CONF'):
            env.pop(key, None)
        env.update(DETECTOR_BACKEND='yolo_world', YOLO_WEIGHTS=str(rt.MODELS / 'yolov8x-worldv2.pt'))
    if env['HAB_PY'] != str(HABITAT_031):
        raise SystemExit(f'HAB_PY is {env["HAB_PY"]}, not Habitat 0.3.1')
    return env


@contextmanager
def private_server(env, log, port):
    """rt.private_server with its 0.40.18 pin replaced by this host's OLLAMA_VERSION; same checks otherwise."""
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.gpu_plan import llm_need_mib, VLM_VISION_WORKSPACE_MIB
    if env['OLLAMA_HOST'] != f'127.0.0.1:{port}':
        raise ValueError('private server host differs from its readiness probe')
    rt.require_idle_ports((port,))
    total, _, free = rt.memory()
    estimate = llm_need_mib([conv.MODEL], rt.STORE, parallel=rt.slots(conv.MODEL))[0] + VLM_VISION_WORKSPACE_MIB
    if total < 23 * 1024 or free < estimate + rt.RESERVE:
        raise ValueError(f'cold {conv.MODEL} needs ~{estimate} MiB plus {rt.RESERVE} MiB reserve; {free} MiB free')
    with rt.managed([rt.BIN, 'serve'], cwd=SRC, env=env, stdout=log, stderr=subprocess.STDOUT) as server:
        for _ in range(60):
            if server.poll() is not None:
                raise RuntimeError(f'private Ollama exited {server.returncode}; see {log.name}')
            try:
                version = rt.api('/api/version', port=port)['version']
                break
            except (OSError, URLError):
                time.sleep(1)
        else:
            raise RuntimeError(f'private Ollama did not start; see {log.name}')
        if version != OLLAMA_VERSION or not Path(f'/proc/{server.pid}/exe').samefile(rt.BIN):
            raise ValueError('unexpected private Ollama executable/version')
        yield server


def attempt_once(dataset, mode, root, env, attempt, receipt):
    rt.require_idle_ports((conv.VLM, conv.DETECTOR, conv.MASK))
    with (root / f'vlm_attempt{attempt}.log').open('xb') as vlm_log, private_server(env, vlm_log, conv.VLM):
        digest, jobs = conv.admission(SRC, env, JOB_CAP)
        cmd = benchmark_command(dataset, mode, root, jobs, attempt)
        conv.save(root / f'receipt_attempt{attempt}.json', dict(receipt, served_digest=digest, jobs=jobs, command=cmd))
        write_status(root, phase='running', attempt=attempt, jobs=jobs)
        log(f'attempt {attempt}: {jobs} jobs: {" ".join(cmd)}')
        rt.require_idle_ports((conv.DETECTOR, conv.MASK))
        return subprocess.run(cmd, cwd=SRC, env=env).returncode


def main():
    dataset, mode = sys.argv[1], sys.argv[2]
    if dataset not in EXPECTED or mode not in ('smoke', 'full'):
        raise SystemExit(__doc__)
    root = CAMPAIGN / f'{dataset}_{mode}'
    root.mkdir(exist_ok=True)
    env = environment(dataset)
    method = (dict(detector='ascent', sam='native', block='cognav_cc', agreement='sink', focused_retry=True)
              if dataset == 'mp3d' else dict(detector='yolo_world', method='hm3d committed defaults'))
    receipt = dict(dataset=dataset, mode=mode, revision=REVISION, source=source_fingerprint(SRC / 'sparx_agency'),
                   split='val', **method,
                   model=conv.MODEL, manifest=rt.manifest_sha256(conv.MODEL), seed=17, pruning=False,
                   habitat=habitat_versions(), expected_episodes=EXPECTED[dataset],
                   ollama=subprocess.check_output([str(rt.BIN), '--version'], text=True).strip().splitlines()[-1],
                   detector_python=str((conv.VISION / 'env-ascent').resolve()))
    conv.save(root / 'receipt.json', receipt)
    start = time.monotonic()
    attempts = 1 if mode == 'smoke' else MAX_ATTEMPTS
    for attempt in range(1, attempts + 1):
        if complete(dataset, mode, root):
            break
        try:
            code = attempt_once(dataset, mode, root, env, attempt, receipt)
        except Exception as error:  # a failed attempt must not end the weekend; the next one resumes
            code = repr(error)
        log(f'attempt {attempt} ended: {code}')
        write_status(root, phase='attempt_ended', attempt=attempt, exit=str(code))
        if source_fingerprint(SRC / 'sparx_agency') != receipt['source']:
            raise SystemExit('Source drift in the frozen snapshot')
        time.sleep(60)
    done = complete(dataset, mode, root)
    write_status(root, phase='complete' if done else 'failed', elapsed_s=time.monotonic() - start)
    log(f'{dataset} {mode}: {"complete" if done else "FAILED"}')
    sys.exit(0 if done else 1)


if __name__ == '__main__':
    main()
