"""Entry 063: fresh, pruning-OFF experiments only. Run as a module with Habitat Python."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import vlm_sequence_runtime as rt
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import digest as checksum
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import read, require, save
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.dataset import MP3DDataset
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import protocol_for
from sparx_agency.tasks.planning.objnav_benchmark_runtime.provenance import source_fingerprint


REPO = Path(__file__).resolve().parents[1]
OUTPUT = REPO / 'runs/mp3d_conversion_063'
MODEL = 'qwen3-vl:8b-instruct'
VLM, DETECTOR, MASK = 11563, 18413, 18416
VISION = rt.MODELS / 'native-vision'
DETECT_MIB = 5120


def selection(args):
    """Reject ambiguous identities and unbounded development runs. O(episodes)."""
    if args.full:
        require(args.split == 'val', 'Full execution is validation only')
        require(args.note.strip(), 'Full validation needs a development disclosure via --note')
        return None
    ids = read(args.ids) if args.ids else args.episodes
    require(isinstance(ids, list) and ids and all(isinstance(i, str) and re.fullmatch(
        r'[A-Za-z0-9]{11}/[0-9]{6}', i) for i in ids) and len(ids) == len(set(ids)),
        'Expected unique scene/content-array-index IDs')
    return ids


def snapshot(root, revision):
    """Materialize only the committed package, unaffected by ongoing edits. O(source size)."""
    require(re.fullmatch('[0-9a-f]{7,40}', revision), 'Pass an explicit commit, not a moving branch')
    rev = subprocess.check_output(['git', 'rev-parse', '--verify', revision + '^{commit}'],
                                  cwd=REPO, text=True).strip()
    src = root / 'source'
    subprocess.run(['git', 'clone', '-q', '--local', '--no-checkout', REPO, src], check=True)
    subprocess.run(['git', 'sparse-checkout', 'set', 'sparx_agency'], cwd=src, check=True)
    subprocess.run(['git', 'checkout', '-q', '--detach', rev], cwd=src, check=True)
    return src, rev


def environment(src: Path, split: str, sam: str):
    """Reuse the workstation's clean environment, never an existing service. O(1)."""
    env = rt.environment(src, MODEL, src / 'unused')
    for key in ('LLM_ANSWERS_RECORD', 'LLM_ANSWERS_REPLAY'):
        env.pop(key, None)
    native = VISION / 'env-ascent/bin/python'
    mask_py = native if sam == 'native' else Path.home() / '.venvs/objnav-detector/bin/python'
    if sam == 'native':
        env['MP3D_NATIVE_MOBILE_SAM'] = str(VISION / 'mobile-sam')
    env.update(SPLIT=split, PERCEPTION='service', SEGMENTATION='1', DETECTOR_BACKEND='ascent',
               DETECTOR_HOST='127.0.0.1', DETECTOR_PORT=str(DETECTOR), SEGMENTER_PORT=str(MASK),
               DFINE_MODEL=str(VISION / 'dfine_x_obj2coco.pth'), DFINE_CONF='0.80', DETECTOR_CONF='0.40',
               OPEN_BACKEND='grounding_dino', OPEN_MODEL=str(VISION / 'groundingdino_swint_ogc.pth'),
               SAM_WEIGHTS=str(rt.MODELS / 'mobile_sam.pt'), SEGMENTER_DEVICE='cuda:0', SEGMENTER_THREADS='4',
               DETECT_PY=str(mask_py), ASCENT_PY=str(native), MODELS=str(rt.MODELS),
               GPU_PLAN_YOLO='gpu', YOLO_VRAM_MIB=str(DETECT_MIB), GPU_PLAN_HABITAT='gpu', GPU_PLAN_LLM='gpu',
               OLLAMA_HOST=f'127.0.0.1:{VLM}', LLM_BASE_URL=f'http://127.0.0.1:{VLM}',
               LLM_NUM_CTX='8192', OLLAMA_CONTEXT_LENGTH='8192', LLM_NUM_GPU='', LLM_VRAM_MIB='0',
               MP3D_ACTION_TRACE='1', OBJNAV_DURABLE_RECORDINGS='1', PYTHONHASHSEED='17',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    return env


def command(root, src, args, ids, jobs):
    """Fix every policy setting except the declared comparison. O(episodes)."""
    mp3d = src / rt.MP3D
    policy = read(mp3d.parent / 'presets/ascent.json')
    require(policy['target_closing']['method'] == 'ascent' and policy['segmentation'], 'Wrong preset')
    policy.setdefault('frontier_lifecycle', {}).update(partition=args.block, micro_frontier_pruning=False)
    save(root / 'policy.json', policy)
    cmd = ['bash', str(mp3d / 'run_benchmark.sh'), '--version', 'v1', '--agent', 'rpt',
           '--perception', 'service', '--detector-backend', 'ascent', '--policy-config', str(root / 'policy.json'),
           '--clustering-block', args.block, '--jobs', str(jobs), '--stall-minutes', '45', '--record-log-only',
           '--record-frontier-clusters', '--full-records', '--allow-shared-gpu', '--output', str(root / 'run')]
    if ids is None:
        return cmd + ['--shard-episodes', '20']
    save(root / 'ids.json', ids)
    cmd += ['--episode-ids-file', str(root / 'ids.json')]
    if args.split == 'train':
        cmd += ['--episodes-per-scene', str(1 + max(int(i.split('/')[1]) for i in ids))]
    return cmd


def admission(src, env, cap):
    """Check actual vision offload before budgeting workers. O(1) probes."""
    subprocess.run([rt.HAB, '-m', rt.__name__, '--image-probe', '3'], cwd=src, env=env, check=True, timeout=360)
    digest = rt.tag_digest(MODEL, port=VLM)
    models = rt.api('/api/ps', port=VLM)['models']
    require(len(models) == 1 and models[0]['digest'] == digest and models[0]['size_vram'] == models[0]['size'] > 0
            and models[0]['context_length'] in (8192, 8192 * rt.slots(MODEL)), 'VLM offload/context mismatch')
    total, used, free = rt.memory()
    ram, capacity = rt.ram_sample()
    jobs = rt.admission(total, used + DETECT_MIB, free - DETECT_MIB, capacity - ram,
                        len(os.sched_getaffinity(0)), rt.slots(MODEL))
    return digest, min(jobs, cap)


def main():
    """Launch one named experiment, without a resume path. O(episodes × steps)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('revision')
    parser.add_argument('--sam', choices=('native', 'ultralytics'), default='native')
    parser.add_argument('--block', choices=('baseline', 'cognav_cc'), default='cognav_cc')
    parser.add_argument('--agreement', choices=('off', 'sink', 'seating', 'both'), default='off')
    parser.add_argument('--focused-retry', action='store_true')
    parser.add_argument('--split', choices=('train', 'val'), required=True)
    parser.add_argument('--note', default='', help='Development and selection disclosure (required for full validation)')
    parser.add_argument('--jobs', type=int, choices=range(1, 7), default=4)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--episodes', nargs='+')
    group.add_argument('--ids', type=Path)
    group.add_argument('--full', action='store_true')
    args = parser.parse_args()
    ids = selection(args)
    require(re.fullmatch('[a-z0-9][a-z0-9_-]+', args.name), 'Use a new experiment slug')
    root = OUTPUT / args.name
    require(shutil.disk_usage(REPO).free > 25 * 1024**3, 'Insufficient disk headroom')
    root.mkdir(parents=True, exist_ok=False)
    src, rev = snapshot(root, args.revision)
    env = environment(src, args.split, args.sam)
    if args.agreement != 'off':
        vocabulary = src / 'sparx_agency/core/mapping/detection/ascent_vocabulary.py'
        require('MP3D_ASCENT_AGREEMENT' in vocabulary.read_text(), 'Unsupported agreement experiment')
    env['MP3D_ASCENT_AGREEMENT'] = args.agreement
    env['MP3D_FOCUSED_RETRY'] = '1' if args.focused_retry else '0'
    receipt = dict(revision=rev, source=source_fingerprint(src / 'sparx_agency'), split=args.split,
                   sam=args.sam, block=args.block, manifest=rt.manifest_sha256(MODEL), model=MODEL,
                   agreement=args.agreement, focused_retry=args.focused_retry,
                   selection=checksum(ids) if ids is not None else 'full',
                   development_note=args.note, held_out_claim=False,
                   driver_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
                   launcher=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), seed=17)
    if args.full:
        data = Path.home() / 'datasets'
        ds = MP3DDataset(data / 'objectnav/mp3d/v1/val', data / 'scene_datasets', protocol_for('v1'))
        targets = {i: ds.episodes[i].category for i in ds.episode_ids()}
        require(len(targets) == 2195 and len(set(targets.values())) == 21, 'Incomplete official release')
        receipt['targets_sha256'] = checksum(targets)
        save(root / 'targets.json', targets)
    rt.require_idle_ports((VLM, DETECTOR, MASK))
    busy = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-compute-apps=pid', '--format=csv,noheader'])
    require(not busy.strip(), 'GPU already has a compute workload')
    start = time.monotonic()
    with (root / 'vlm.log').open('xb') as log, rt.private_server(src, MODEL, env, log, port=VLM):
        digest, jobs = admission(src, env, args.jobs)
        cmd = command(root, src, args, ids, jobs)
        save(root / 'receipt.json', dict(receipt, served_digest=digest, jobs=jobs, command=cmd))
        rt.require_idle_ports((DETECTOR, MASK))
        subprocess.run(cmd, cwd=src, env=env, check=True)
    require(receipt['source'] == source_fingerprint(src / 'sparx_agency'), 'Source drift')
    save(root / 'elapsed.json', {'seconds': time.monotonic() - start})


if __name__ == '__main__':
    main()
