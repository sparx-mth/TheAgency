"""Entry 065: one CSV-gated batch. Run with Habitat Python from the experiment root."""
import argparse
import csv
import gzip
import json
import os
import re
import shutil
import signal
import socket
import subprocess as sp
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen

ROOT = Path.cwd()
SELECTION = ROOT / 'selection'
DATA = Path.home() / 'datasets'
OBSERVER = Path(__file__).with_name('ascent_observer.py').absolute()
SERVICES = [('qwen25', 'qwen2_5', 'QWEN2_5'), ('blip2itm', 'blip2itm', 'BLIP2ITM'),
            ('sam', 'mobile_sam', 'SAM'), ('grounding_dino', 'gdino', 'GROUNDING_DINO'),
            ('ram', 'ram', 'RAM'), ('dfine', 'dfine', 'DFINE')]


def require(test, message):
    if not test:
        raise RuntimeError(message)


def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2)
        f.write('\n')


def read(path):
    return json.loads(path.read_text())


def read_lines(path):
    return list(map(json.loads, path.read_text().splitlines()))


def gpu_pids():
    return set(sp.check_output(['nvidia-smi', '-i', '0', '--query-compute-apps=pid',
                                '--format=csv,noheader,nounits'], text=True).split())


def guard(allowed=()):
    state = sp.run(['systemctl', '--user', 'is-active', 'mp3d-pruning-4390.service'],
                   stdout=sp.PIPE, text=True, check=False).stdout.strip()
    require(state == 'inactive', 'Pruning service not inactive')
    require(not (gpu_pids() - set(map(str, allowed))), 'GPU has a different compute workload')
    require(shutil.disk_usage(ROOT).free > 25 * 1024**3, 'Disk headroom below 25 GiB')


def sandbox(folder, ref):
    folder.mkdir(parents=True)
    for name in ('ascent', 'constants.py', 'model_api', 'third_party', 'experiments', 'pretrained_weights',
                 'dummy_policy.pth', 'RedNet', 'statistic_priors'):
        (folder / name).symlink_to(ref / name)


def single_start(folder, row):
    k = row['episode_id']
    scene, index = k.split('/')
    val = DATA / 'objectnav/mp3d/v1/val'
    local = folder / 'data/datasets/objectnav/mp3d/v1/val'
    (local / 'content').mkdir(parents=True)
    (folder / 'data/scene_datasets').symlink_to(DATA / 'scene_datasets')
    shutil.copyfile(val / 'val.json.gz', local / 'val.json.gz')
    file = f'content/{scene}.json.gz'
    with gzip.open(val / file) as stream:
        block = json.load(stream)
    ep = block['episodes'][int(index)]
    require(scene == row['scene'] == Path(ep['scene_id']).stem and ep['object_category'] == row['target'], k)
    block['episodes'] = [ep]
    with gzip.open(local / file, 'xt') as stream:
        json.dump(block, stream)
    save(folder / 'identity.json', dict(episode_id=k, scene=scene, target=row['target'],
         position=ep['start_position'], rotation=ep['start_rotation'], csv=row, new_reference=True))


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=25)
        except sp.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def launch(py, args, cwd, env, log):
    with log.open('xb') as output:
        return sp.Popen([py, '-B', '-u', OBSERVER, *args], cwd=cwd, env=env,
                        stdout=output, stderr=sp.STDOUT, start_new_session=True)


@contextmanager
def models(previous, batch, cpu_sam):
    guard()
    ref = previous / 'ref'
    py = previous / 'env/bin/python'
    revision = sp.check_output(['git', 'rev-parse', 'HEAD'], cwd=ref, text=True).strip()
    require(revision.startswith('8f7bbf90') and revision == (ROOT/'provenance/ascent-revision.txt').read_text().strip(),
            'Wrong reference checkout')
    sp.run(['git', 'diff', '--quiet', 'HEAD', '--', '*.py', '*.yaml'], cwd=ref, check=True)
    folder = batch / 'services'
    sandbox(folder, ref)
    paths = [ref] + [ref / 'third_party' / d for d in ('GroundingDINO', 'MobileSAM', 'recognize-anything')]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), OUT_HOST='127.0.0.1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='3', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='3', CUDA_VISIBLE_DEVICES='0',
               NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost')
    ports = {key + '_PORT': str(port) for port, (_, _, key) in enumerate(SERVICES, 13181)}
    env.update(ports)
    for port in ports.values():
        with socket.socket() as sock:
            require(sock.connect_ex(('127.0.0.1', int(port))) != 0, 'Service port busy: ' + port)
    processes = {}
    try:
        for model, endpoint, key in SERVICES:
            cpu = model in ('ram', 'blip2itm') or (cpu_sam and model == 'sam')
            port = ports[key + '_PORT']
            svc_env = dict(env, CUDA_VISIBLE_DEVICES='' if cpu else '0', OMP_NUM_THREADS='5', MKL_NUM_THREADS='5')
            pro = launch(py, ['serve', model, port], folder, svc_env, folder / (model+'.log'))
            processes[model] = pro
            print('loading', model, 'cpu' if cpu else 'cuda:0', pro.pid, flush=True)
            deadline = time.monotonic() + 300
            while True:
                require(pro.poll() is None and time.monotonic() < deadline, 'Failed to load ' + model)
                try:
                    with urlopen(f'http://127.0.0.1:{port}/{endpoint}', timeout=3) as resp:
                        require(resp.status == 200, endpoint)
                    break
                except OSError:
                    time.sleep(2)
        require(str(processes['qwen25'].pid) in gpu_pids(), 'Qwen is not on GPU')
        save(folder/'placement.json', dict(ports=ports, cpu_sam=cpu_sam, revision=revision,
             pids={key: v.pid for key, v in processes.items()}))
        yield py, env, processes
    finally:
        for pro in reversed(list(processes.values())):
            stop(pro)
        for _ in range(30):
            if not gpu_pids():
                break
            time.sleep(1)


def verify(folder):
    log = (folder / 'run.log').read_text()
    require('START VERIFIED ' + read(folder/'identity.json')['episode_id'] in log, 'Unverified start')
    require(not re.search(r'Traceback|timed out|Request failed|Error:|out of memory', log, re.I), 'Invalid transport/runtime')
    metrics = {k: float(v) for k, v in re.findall(r'Average episode (\w+): ([-.\d]+)', log)}
    steps = read_lines(folder/'decisions.jsonl')
    outcomes = read_lines(folder/'outcomes.jsonl')
    actions = list(map(int, (folder/'actions.txt').read_text().splitlines()))
    n = len(actions)
    require(0 < n <= 500 and n == metrics['num_steps'] == len(steps) == len(outcomes), 'Incomplete rollout')
    for j, (a, d, o) in enumerate(zip(actions, steps, outcomes)):
        require(j == d['step'] == o['step'] and a == d['action'] == o['action'] and o['done'] == (j == n-1), j)
    http = read_lines(folder/'http.jsonl')
    require(http and all(r['status']==200 for r in http), 'Service failed')
    require(len(list((folder/'video').glob('*.mp4'))) == 1, 'Missing reference video')
    require(metrics['success'] == outcomes[-1]['success'] and
            abs(metrics['distance_to_goal'] - outcomes[-1]['distance']) < .0001, 'Metrics disagree')
    if metrics['success']:
        require(actions[-1] == 0 and outcomes[-1]['distance'] < .1, 'Success requires in-zone STOP')
    save(folder/'metrics.json', metrics)
    return bool(metrics['success'])


def evaluate(folder, py, env, processes):
    guard(p.pid for p in processes.values())
    pro = launch(py, ['record'], folder, dict(env, VLFM_RECORD_ACTIONS_DIR=str(folder)), folder/'run.log')
    start = time.monotonic()
    try:
        while pro.poll() is None:
            require(all(p.poll() is None for p in processes.values()), 'Lost service')
            latest = folder/'decisions.jsonl'
            latest = latest if latest.exists() else folder/'run.log'
            require(time.time() - latest.stat().st_mtime < 300 and time.monotonic()-start < 3600, 'Stalled evaluator')
            mem = sp.check_output(['nvidia-smi','-i','0','--query-gpu=timestamp,memory.free,utilization.gpu',
                                   '--format=csv,noheader,nounits'], text=True)
            with (folder/'gpu.csv').open('a') as f:
                f.write(mem)
            time.sleep(6)
        require(pro.returncode == 0, f'Evaluation exit {pro.returncode}: {folder}')
    finally:
        stop(pro)
    return verify(folder)


def current(ids, batch):
    # Use the same launcher and snapshot; the only command change is enabling its native HUD.
    import run_mp3d_conversion as trial
    guard()
    trial.OUTPUT = ROOT/'latest'
    base_command = trial.command

    def with_video(*args):
        cmd = base_command(*args)
        cmd[cmd.index('--record-log-only')] = '--record'
        return cmd

    trial.command = with_video
    rev = (ROOT/'provenance/ours-revision.txt').read_text().strip()
    sys.argv = ['run_mp3d_conversion', batch, rev, '--split', 'val', '--sam', 'native', '--block', 'cognav_cc',
                '--agreement', 'off', '--jobs', '3', '--episodes', *ids]
    print('Starting current pruning-OFF:', ids, flush=True)
    trial.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous', type=Path, help='Existing private ref and env directory')
    parser.add_argument('batch')
    parser.add_argument('--cpu-sam', action='store_true')
    args = parser.parse_args()
    require(re.fullmatch(r'[a-z][a-z0-9_-]+', args.batch), 'Use a fresh batch name')
    previous = args.previous.resolve()
    batch = ROOT/'ascent'/args.batch
    batch.mkdir()
    cohort = set((SELECTION/'failed_698_ids.txt').read_text().splitlines())
    with (SELECTION/'ascent150_episodes.csv').open(encoding='utf-8-sig') as stream:
        wins = {r['episode_id']:r for r in csv.DictReader(stream) if r['ascent_success']=='1'}
    # Count each trial once. Never retry a valid loss or cherry-pick the latest system's outcome.
    measured = {}
    for file in sorted((ROOT/'latest').glob('*/run/*/episodes.jsonl')):
        for r in read_lines(file):
            require(not r.get('agent_error') and r['episode_id'] not in measured, 'Invalid latest record')
            measured[r['episode_id']] = r['success']
    done = {}
    for file in sorted((ROOT/'ascent').glob('*/*/*/metrics.json')):
        k = read(file.with_name('identity.json'))['episode_id']
        require(k in cohort and k not in done and (k in wins or k in read(SELECTION/'carried.json')), k)
        done[k] = bool(read(file)['success'])
    accepted = [k for k,win in done.items() if win and not measured.get(k,False)]
    scenes = {k.split('/')[0] for k in accepted}
    require(len(scenes)==len(accepted)<=5, 'Repeated scene')
    if len(scenes)<5:
        with models(previous, batch, args.cpu_sam) as (py, env, processes):
            for row in read(SELECTION/'ranked.json'):
                k = row['episode_id']
                if k in done or row['scene'] in scenes:
                    continue
                require(k in wins and k in cohort and row['target']==wins[k]['target'] and
                        re.fullmatch(r'[A-Za-z0-9]{11}/\d{6}',k), 'Not a CSV success in cohort')
                folder = batch / k
                sandbox(folder, previous/'ref')
                single_start(folder, row)
                print('Starting reference:', k, row['target'], flush=True)
                if evaluate(folder, py, env, processes):
                    scenes.add(row['scene'])
                    accepted.append(k)
                print('Verified reference wins excluding ties:', accepted, flush=True)
                if len(scenes)==5:
                    break
    ids = [k for k in accepted if k not in measured]
    save(batch/'to_measure.json', ids)
    if ids:
        current(ids, args.batch)


if __name__ == '__main__':
    main()
