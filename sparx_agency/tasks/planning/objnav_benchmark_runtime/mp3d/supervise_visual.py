"""Run one frozen MP3D service arm under systemd; no source checkout or publication."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
from importlib.metadata import version
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import multifloor_report
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import vlm_sequence_runtime as rt
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import (
    SCENES, TOTAL, progress, read, repair_tails, save)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.provenance import source_fingerprint

SOURCE = Path(__file__).resolve().parents[5]
MODEL = 'qwen3-vl:8b-instruct'
SIM = '0.3.1'
PRIMARY = 'ascent-multifloor'
DETECTOR_MIB = 4096
REDNET_MIB = 1536
PORTS = (11563, 18413, 18416, 18117)
MODULE = 'sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d'


def pin(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f'Frozen identity changed: {path}')
    else:
        save(path, value)


def environment(root, primary):
    python = Path(sys.executable)
    if python.parent.parent.name != 'ascent_nav' or version('habitat-sim') != SIM:
        raise ValueError('Use ascent_nav with habitat-sim 0.3.1')
    binary = shutil.which('ollama')
    if binary is None:
        raise FileNotFoundError('Ollama executable required')
    env = rt.environment(SOURCE, MODEL, root / 'unused')
    env.pop('LLM_ANSWERS_RECORD')
    native = rt.MODELS / 'native-vision'
    detector = native / 'env-ascent/bin/python'
    env.update(PATH=str(Path(binary).parent) + os.pathsep + os.defpath,
               HAB_PY=str(python), MP3D_REQUIRED_SIM=SIM, PERCEPTION='service', SEGMENTATION='1',
               MP3D_SCENES_DIR=str(Path.home() / 'datasets/mp3d/scene_datasets'),
               DETECT_PY=str(detector), ASCENT_PY=str(detector), MP3D_NATIVE_MOBILE_SAM=str(native / 'mobile-sam'),
               DETECTOR_PORT=str(PORTS[1]), SEGMENTER_PORT=str(PORTS[2]), SEGMENTER_DEVICE='cuda:0',
               GPU_PLAN_YOLO='gpu', YOLO_VRAM_MIB=str(DETECTOR_MIB), GPU_PLAN_HABITAT='gpu',
               GPU_PLAN_LLM='gpu', LLM_VRAM_MIB='0', ALLOW_SHARED_GPU='1',
               OLLAMA_HOST=f'127.0.0.1:{PORTS[0]}', LLM_BASE_URL=f'http://127.0.0.1:{PORTS[0]}',
               LLM_NUM_CTX='8192', OLLAMA_CONTEXT_LENGTH='8192', LLM_NUM_GPU='', LLAMA_ARG_CACHE_RAM='0',
               MP3D_ACTION_TRACE='1', OBJNAV_DURABLE_RECORDINGS='1', PYTHONHASHSEED='17',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
               HABITAT_SIM_LOG='quiet', MAGNUM_LOG='quiet', OPENCV_FOR_THREADS_NUM='1')
    if primary:
        env.update(REDNET_PY=str(python), REDNET_DEVICE='cuda:0', REDNET_THREADS='2',
                   REDNET_PORT=str(PORTS[3]), REDNET_VRAM_MIB=str(REDNET_MIB))
    return env


def admit(env, primary, support):
    port = PORTS[0]
    digest = rt.tag_digest(MODEL, port=port)
    probe = [sys.executable, '-m', rt.__name__, '--image-probe', '3']
    subprocess.run(probe, cwd=SOURCE, env=env, timeout=360, check=True)
    models = rt.api('/api/ps', port=port)['models']
    if len(models) != 1 or models[0]['digest'] != digest or models[0]['name'] != MODEL:
        raise ValueError('Unexpected VLM identity')
    model = models[0]
    if not 0 < model['size_vram'] == model['size'] or model['context_length'] not in (8192, 8192 * rt.slots(MODEL)):
        raise RuntimeError('Qwen image probe did not achieve full GPU placement at the requested context')
    pin(support / 'model.json', dict(model=MODEL, digest=digest, manifest=rt.manifest_sha256(MODEL),
                                     ollama=rt.api('/api/version', port=port)['version']))
    total, used, free = rt.memory()
    ram, capacity = rt.ram_sample()
    reserve = DETECTOR_MIB + (REDNET_MIB if primary else 0)
    jobs = rt.admission(total, used + reserve, free - reserve, capacity - ram,
                        len(os.sched_getaffinity(0)), rt.slots(MODEL))
    save(support / 'admission.json', dict(jobs=jobs, used_mib=used, total_mib=total, services_mib=reserve,
                                          renderer_mib=rt.PROFILE.renderer_mib, available_ram_mib=capacity - ram))
    return jobs, digest


@contextmanager
def private_vlm(env, support, primary):
    rt.require_idle_ports(PORTS if primary else PORTS[:3])
    with (support / 'ollama.log').open('ab') as log, rt.managed(
            ['ollama', 'serve'], cwd=SOURCE, env=env, stdout=log, stderr=subprocess.STDOUT) as server:
        for _ in range(60):
            if server.poll() is not None:
                raise RuntimeError('Private Ollama exited during startup')
            try:
                rt.api('/api/version', port=PORTS[0])
                break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError('Private Ollama unavailable')
        yield server


def check_config(cfg, primary, digest):
    method = cfg['method']
    visual = method.get('visual_multifloor')
    if (cfg['runtime']['habitat-sim'] != SIM or cfg['seed'] != 17 or cfg['split'] != 'val'
            or cfg['protocol']['navmesh'] != 'agent' or cfg['renderer'] != 'cuda gpu 0'
            or method['llm_identity']['digest'] != digest or method['llm']['model'] != MODEL
            or method['llm']['num_ctx'] != 8192 or method['detector']['metadata']['backend'] != 'ascent'
            or method['segmenter']['model'] != 'mobile_sam.pt' or method['ground_truth_semantics']
            or bool(visual) != primary or method['allow_stair_traversal'] != primary):
        raise ValueError('Unexpected MP3D runtime, service or treatment')
    if primary and (visual['mode'] != 'active' or visual['strategy'] != 'terminal' or visual['priors'] != 'none'
                    or visual['allow_return'] or visual['services']['rednet']['device'] != 'cuda:0'):
        raise ValueError('Wrong RedNet device or visual treatment')


def watch(out, support, processes, primary, digest):
    launcher, server, governor = processes
    checked = set()
    last_count, changed = -1, time.monotonic()
    while launcher.poll() is None:
        if server.poll() is not None or governor.poll() is not None:
            raise RuntimeError('VLM or resource governor exited')
        for path in out.glob('*/shard_*/run.json'):
            if path not in checked:
                cfg = read(path)['config']
                check_config(cfg, primary, digest)
                if not cfg['starts_validated'] or not cfg['published_geodesic_agreement']['accepted']:
                    raise ValueError(f'Unverified start distances: {path}')
                checked.add(path)
        count, errors = progress(out)
        if count != last_count:
            last_count, changed = count, time.monotonic()
            print(time.ctime(), out.name, count, '/', TOTAL, 'agent errors:', errors, flush=True)
        if time.monotonic() - changed > 3600:
            raise RuntimeError('No completed episode for one hour')
        save(support / 'status.json', dict(phase='running', episodes=count, errors=errors,
                                            time=time.time(), launcher=launcher.pid))
        try:
            launcher.wait(timeout=30)
        except subprocess.TimeoutExpired:
            continue
    if launcher.returncode:
        raise RuntimeError(f'Launcher exit {launcher.returncode}; retain all journal prefixes')


def launch(out, support, preset, env):
    primary = preset == PRIMARY
    with private_vlm(env, support, primary) as server:
        jobs, digest = admit(env, primary, support)
        jobs_file = support / 'jobs'
        jobs_file.write_text(str(jobs))
        plan = out / 'gpu_plan.json'
        if plan.exists():
            env['GPU_PLAN_REPLAY'] = str(plan)
        command = ['bash', str(SOURCE / rt.MP3D / 'run_benchmark.sh'), '--version', 'v1', '--agent', 'rpt',
                   '--preset', preset, '--perception', 'service', '--clustering-block', 'cognav_cc',
                   '--allow-shared-gpu', '--full-records', '--record-log-only', '--record-frontier-clusters',
                   '--jobs', str(jobs), '--jobs-file', str(jobs_file), '--shard-episodes', '20',
                   '--stall-minutes', '30', '--output', str(out)]
        print(time.ctime(), command, flush=True)
        subprocess.run(command + ['--preflight'], cwd=SOURCE, env=env, check=True, timeout=1200)
        cfg = read(out / 'preflight.json')['configuration']
        check_config(cfg, primary, digest)
        if (cfg['dataset']['episode_count'], cfg['dataset']['scene_count']) != (TOTAL, SCENES):
            raise ValueError('Not the complete validation split')
        pin(support / 'preflight.json', {k: cfg[k] for k in ('method', 'runtime', 'protocol', 'seed', 'renderer')})
        env['GPU_PLAN_REPLAY'] = str(plan)
        repair_tails(out)
        gov = [sys.executable, '-u', '-m', MODULE + '.jobs_governor', '--jobs-file', str(jobs_file),
               '--ceiling', str(jobs), '--log', str(support / 'governor.csv')]
        with rt.managed(gov, cwd=SOURCE, env=env) as governor, rt.managed(command, cwd=SOURCE, env=env) as launcher:
            watch(out, support, (launcher, server, governor), primary, digest)


def validate(out, support, primary):
    summary = read(out / 'campaign_summary.json')
    if not summary['complete'] or summary['episodes'] != TOTAL or summary['scenes_with_rows'] != SCENES:
        raise RuntimeError('Incomplete campaign')
    digest = read(support / 'model.json')['digest']
    for path in out.glob('*/shard_*/run.json'):
        cfg = read(path)['config']
        check_config(cfg, primary, digest)
        if not cfg['starts_validated'] or cfg['source_sha256'] != read(support / 'source.json')['source']:
            raise ValueError(f'Wrong source or unverified starts: {path}')
    data = multifloor_report.report([('F' if primary else 'A', out)])
    save(support / 'report.json', data)
    if data['episodes'] != TOTAL or any(data['errors'].values()):
        raise ValueError('Review incomplete evidence or agent errors; never remove scored rows')
    save(support / 'status.json', dict(phase='validated', episodes=TOTAL, errors=0, time=time.time()))
    print('Validated', out.name, summary['overall'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--preset', choices=(PRIMARY, 'ascent'), default=PRIMARY)
    args = parser.parse_args()
    root = args.root.resolve()
    primary = args.preset == PRIMARY
    out = root / ('F' if primary else 'A')
    support = root / 'support' / out.name
    support.mkdir(parents=True, exist_ok=True)
    with (root / 'campaign.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        env = environment(root, primary)
        pin(support / 'source.json', dict(source=source_fingerprint(), interpreter=sys.executable, preset=args.preset))
        summary = out / 'campaign_summary.json'
        if not summary.exists() or not read(summary)['complete']:
            if shutil.disk_usage(root).free < 40 * 1024**3:
                raise RuntimeError('Insufficient recording headroom')
            launch(out, support, args.preset, env)
        validate(out, support, primary)


if __name__ == '__main__':
    main()
