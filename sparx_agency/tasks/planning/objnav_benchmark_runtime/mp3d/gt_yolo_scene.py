"""Run a paired MP3D detector comparison on one house. Entry point: scripts/run_gt_yolo_scene.sh."""
import argparse
from contextlib import closing
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys

import numpy as np

from sparx_agency.tasks.planning.objnav_benchmark.results_io import write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.geodesic import ViewPointDistance, view_point_positions
from sparx_agency.tasks.planning.objnav_benchmark_runtime.hm3d.episode_levels import open_pathfinder
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.dataset import MP3DDataset
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_diagnostics import (
    POSE_FIELDS, ReferenceReplay, check_pose, episode, recording)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_maps import HouseGrid
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_report import DETECTOR_LABELS, publish
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import protocol_for

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
POLICY = {'segmentation': False}
MODULE = 'sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_scene'
DEFAULT_SCENE, DEFAULT_SEED, DEFAULT_COUNT = '2azQ1b91cZZ', 17, 50
OFFICE_COHORT = HERE/'sets'/'gt_yolo_val50.json'
MODELS = Path.home()/'models'/'detector_eval'
DETECTORS = {
    'yolo': dict(backend='yolo_world', args=['--detector-backend', 'yolo_world'], env={}),
    'dfine': dict(backend='closed_open', args=['--detector-backend', 'closed_open'],
                  env=dict(OPEN_BACKEND='grounding_dino', DFINE_CONF='0.55', DETECTOR_CONF='0.05',
                           DFINE_MODEL=str(MODELS/'dfine-large-obj2coco-e25'), OPEN_MODEL=str(MODELS/'grounding_dino'))),
}


def read(path):
    return json.loads(path.read_text())


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f'Frozen input changed: {path}. Use a fresh --output for a different experiment.')
    else:
        write_atomically(path, json.dumps(value, indent=2, allow_nan=False))


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def cohort_episodes(scene, seed, count, pool, dataset_rows):
    if len(pool) < count:
        raise ValueError(f'{scene} has {len(pool)} reachable validation starts, fewer than {count}')
    pinned = (scene, seed, count) == (DEFAULT_SCENE, DEFAULT_SEED, DEFAULT_COUNT)
    if pinned:
        spec = read(OFFICE_COHORT)
        chosen = spec['episode_ids']
        if ((spec['dataset'], spec['split'], spec['scene'], spec['seed']) != ('mp3d_v1', 'val', scene, seed)
                or len(chosen) != count or len(set(chosen)) != count or set(chosen).difference(pool)):
            raise ValueError('Invalid or unreachable IDs in the frozen office cohort; no substitutions allowed')
    else:
        chosen = sorted(random.Random(seed).sample(sorted(pool), count))
    episodes = [dict(episode_id=i, source_id=dataset_rows[i].source_episode_id, target=dataset_rows[i].category,
                     start_position=list(dataset_rows[i].start_position), start_rotation_wxyz=list(dataset_rows[i].start_rotation_wxyz))
                for i in chosen]
    if pinned:
        encoded = json.dumps(episodes, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        if hashlib.sha256(encoded).hexdigest() != spec['identity_sha256']:
            raise ValueError('Published starts, orientations, targets or IDs differ from the frozen office cohort')
    return episodes


def prepare(args, ds, root):
    # Use identical protocol geometry for the selection and the common map, not an explored-map bounding box.
    sample = next(iter(ds.episodes.values())); glb, _ = ds.scene_assets(sample)
    annotations = (*ds.semantic_assets(sample), ds.semantic_scene_dataset_config())
    with closing(open_pathfinder(glb)) as sim:
        pf = sim.pathfinder; grid = HouseGrid.from_mesh(pf.build_navmesh_vertices(), args.cell_m)
        fields, pool = {}, []
        for e in ds.episodes.values():
            if e.goals_key not in fields:
                fields[e.goals_key] = ViewPointDistance(pf, view_point_positions(ds.goals_for(e)))
            if math.isfinite(fields[e.goals_key].distance(e.start_position)):
                pool.append(e.episode_id)
        area = float(pf.navigable_area)
    episodes = cohort_episodes(args.scene_id, args.seed, args.episodes, pool, ds.episodes)
    manifest = dict(schema=1, scene=args.scene_id, seed=args.seed, model=args.model, cell_m=args.cell_m,
                    navmesh_area_m2=area, reachable_starts=len(pool), dataset=ds.manifest(),
                    annotation_sha256={p.name: sha256(p) for p in annotations}, policy=POLICY, episodes=episodes)
    freeze(root/'manifest.json', manifest); freeze(root/'policy.json', POLICY)
    return manifest, grid


def ids_of(manifest: dict) -> list:
    return [e['episode_id'] for e in manifest['episodes']]


def checked_arm(root: Path, arm: str, manifest: dict):
    ids = ids_of(manifest); out = root/arm
    meta = read(out/'run.json'); c = meta['config']; m = c['method']; det = m['detector']['metadata']
    backend = 'ground_truth' if arm == 'gt' else DETECTORS[arm]['backend']
    if not (meta.get('finished_utc') and meta['n_episodes'] == len(ids) and (out/'summary.json').is_file()
            and not c['lean_records'] and c.get('checkpoint_protocol') == 'artifacts-before-score/v1'
            and c['recording']['enabled'] and not c['recording']['video']):
        raise ValueError(f'{out}: expected a complete, durable log-only run with full diagnostics')
    if not (c['selected_episode_ids'] == c['episode_ids'] == ids and c['scenes'] == [manifest['scene']]
            and c['dataset'] == manifest['dataset'] and c['split'] == 'val' and c['seed'] == manifest['seed']
            and c['starts_validated'] and not c['excluded_unreachable_episode_ids']):
        raise ValueError(f'{out}: changed cohort, dataset or seed')
    if not (det['backend'] == backend and (c.get('perception') == 'ground-truth') == (arm == 'gt')
            and m['pipeline_variant'] == 'rpt' and not m['segmentation']['enabled'] and 'segmenter' not in m
            and m['llm_identity']['model'] == manifest['model'] and m['llm_identity']['digest'] and not m.get('llm_answers')):
        raise ValueError(f'{out}: wrong detector, segmentation, policy or VLM')
    cfg = det['detector_config']
    if arm=='gt' and (cfg['min_pixels'], cfg['on_object_m']) != (64, .25):
        raise ValueError('Unexpected GT reference configuration')
    if arm=='yolo' and (cfg['conf_thresh'] != .05 or not det.get('checkpoint_sha256')):
        raise ValueError('Unexpected YOLO emission threshold or missing checkpoint identity')
    if arm=='dfine' and (cfg['closed']['conf_thresh'] != .55 or cfg['conf_thresh'] != .05 or cfg['open_vocab_backend'] != 'grounding_dino'
                         or not det.get('checkpoint_sha256')):
        raise ValueError('Unexpected D-FINE or Grounding DINO threshold, open backend, or missing checkpoint identity')
    if not np.isclose(c['navmesh_by_scene'][manifest['scene']]['navigable_area_m2'], manifest['navmesh_area_m2']):
        raise ValueError('Analysis navmesh differs from the one used for navigation')
    with (out/'episodes.jsonl').open() as f:
        rows = [json.loads(line) for line in f]
    if [r['episode_id'] for r in rows] != ids:
        raise ValueError(f'{out}: extra, missing, reordered, or duplicate episode rows')
    starts = []
    for e, r in zip(manifest['episodes'], rows):
        if (r['scene_id'], r['target_category']) != (manifest['scene'], e['target']) or r['agent_error'] or r['termination']=='agent_error':
            raise ValueError(f'{out}: wrong scene, goal, or agent error in {r["episode_id"]}')
        folder = recording(out, r['episode_id'])
        for file in ('steps.jsonl','map_journal.npz','metrics.json','episode.json','trajectory.csv'):
            if not (folder/file).is_file():
                raise ValueError(f'Missing recording: {folder/file}')
        with (folder/'trajectory.csv').open() as f:
            start = next(csv.DictReader(f))
        if int(start['step']) != 0:
            raise ValueError(f'Missing reset pose: {folder}')
        pose = [float(start[k]) for k in POSE_FIELDS]; starts.append(pose)
        x, h, z = e['start_position']; w, _, qy, _ = e['start_rotation_wxyz']
        # The adapter settles only the height onto the agent navmesh at reset.
        if abs(pose[2]-h) > .5001:
            raise ValueError(f'Unexpected reset height: {folder}')
        check_pose(pose, [-z, -x, pose[2], 2*math.atan2(qy, w), 0])
    return c, rows, starts


def paired_controls(gt, yolo, allow_source_diff=False):
    a, _, sa = gt; b, _, sb = yolo
    for k in ('protocol','kinematics','dataset','source_sha256','seed','renderer','navmesh_by_scene','agent_converter','evaluation'):
        if k == 'source_sha256' and allow_source_diff:
            continue
        if a[k] != b[k]:
            raise ValueError(f'Non-detector run setting differs: {k}')
    treatment = {'ground_truth','ground_truth_semantics','perception','publishable','detector','detector_url','detector_timeout_s'}
    ma, mb = a['method'], b['method']
    changed = sorted(k for k in (set(ma)|set(mb))-treatment if ma.get(k) != mb.get(k))
    if changed:
        raise ValueError(f'Non-detector method settings differ: {changed}')
    for first, second in zip(sa, sb):
        check_pose(first, second)


def launch(root: Path, arm: str, manifest: dict, ds: MP3DDataset):
    out = root/arm; ids = ids_of(manifest)
    env = dict(os.environ, OBJNAV_REPO=str(REPO), HAB_PY=sys.executable, MP3D_EPISODES_DIR=str(ds.episodes_dir),
               MP3D_SCENES_DIR=str(ds.scenes_dir), SPLIT='val', SEED=str(manifest['seed']), LLM_SEED=str(manifest['seed']),
               LLM_TEMPERATURE='0', LLM_MODEL=manifest['model'], DETECTOR_CONF='0.05', SEGMENTATION='0',
               VALIDATE_STARTS='1', EXCLUDE_UNREACHABLE='0', GT_ON_OBJECT_M='', GT_MIN_PIXELS='', OBJNAV_DURABLE_RECORDINGS='1')
    if any(env.get(k) for k in ('LLM_ANSWERS_REPLAY', 'LLM_ANSWERS_RECORD')):
        raise ValueError('Unset LLM_ANSWERS_REPLAY/RECORD: this comparison uses live frontier queries')
    if manifest['model']=='qwen2.5vl:3b':
        env.setdefault('LLM_VRAM_MIB', '4000')  # external Ollama may not expose its manifests on the host
    if (out/'episodes.jsonl').exists() and (out/'gpu_plan.json').is_file():
        env['GPU_PLAN_REPLAY'] = str(out/'gpu_plan.json')
    cmd = ['bash', str(HERE/'run_benchmark.sh'), '--scene', manifest['scene'], '--output', str(out), '--agent','rpt',
           '--full-records','--record-log-only','--policy-config',str(root/'policy.json'),
           '--perception','ground-truth' if arm=='gt' else 'service']
    if arm != 'gt':
        cmd += DETECTORS[arm]['args']; env.update(DETECTORS[arm]['env'])
    cmd.append('--episode-ids'); cmd.extend(ids)
    subprocess.run(cmd, cwd=REPO, env=env, check=True)


def analyze(root: Path, ds: MP3DDataset, manifest: dict, grid: HouseGrid, checked: dict, det: str, allow_source_diff=False):
    arms = ('gt', det)
    paired_controls(*[checked[a] for a in arms], allow_source_diff=allow_source_diff); cfg = checked['gt'][0]
    software = cfg['renderer'].startswith('software')
    if software and not os.environ.get('_GT_YOLO_MESA_REPLAY'):
        env = dict(os.environ, _GT_YOLO_MESA_REPLAY='1', __EGL_VENDOR_LIBRARY_FILENAMES=os.getenv(
            'MESA_EGL_VENDOR', '/usr/share/glvnd/egl_vendor.d/50_mesa.json'))
        subprocess.run(['unshare','-rm','sh','-c','mount -t tmpfs none /dev/dri && exec "$@"','_',sys.executable,
                        '-m',MODULE,'--replay-worker',str(root)], env=env, check=True)
        return
    replay = ReferenceReplay(ds, manifest['seed'], -1 if software else cfg['gpu_device'])
    by, totals = {}, {}
    with closing(replay.env):
        for arm in arms:
            c, records, _ = checked[arm]; by[arm] = []; totals[arm] = np.zeros((2,*grid.mask.shape), dtype=np.int64)
            for i, row in enumerate(records, 1):
                print(f'Semantic replay {arm} {i}/{len(records)}: {row["episode_id"]}', flush=True)
                stats, entries, returns, _ = episode(root/arm, arm, row, c, grid, replay)
                by[arm].append(stats); totals[arm][0] += entries; totals[arm][1] += returns
    publish(root/'analysis', manifest, grid, totals, by, det)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene-id', metavar='SCENE_ID', default=os.getenv('SCENE_ID', DEFAULT_SCENE))
    p.add_argument('--episodes', type=int, default=DEFAULT_COUNT, help='Number of matched starts (default 50; use 1 for a smoke)')
    p.add_argument('--seed', type=int, default=DEFAULT_SEED); p.add_argument('--cell-m', type=float, default=.25)
    p.add_argument('--model', default=os.getenv('LLM_MODEL','qwen2.5vl:3b')); p.add_argument('--output', type=Path)
    p.add_argument('--detector', choices=sorted(DETECTORS), default='yolo', help='Detector arm compared with GT; the GT arm is shared')
    data = Path(os.getenv('DATA', Path.home()/'datasets'))
    p.add_argument('--episodes-dir', type=Path, default=os.getenv('MP3D_EPISODES_DIR',data/'objectnav/mp3d/v1/val'))
    p.add_argument('--scenes-dir', type=Path, default=os.getenv('MP3D_SCENES_DIR',data/'scene_datasets'))
    p.add_argument('--allow-source-diff', action='store_true', help='Pair arms whose runs hashed different Python sources, e.g. after an analysis-only edit')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true', help='Validate assets and freeze starts; run no episodes')
    mode.add_argument('--analyze-only', action='store_true', help='Regenerate the report from completed recordings')
    mode.add_argument('--replay-worker', type=Path, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.replay_worker:
        root = args.replay_worker; saved = read(root/'manifest.json'); paths = read(root/'input_paths.json')
        args.scene_id, args.model, args.seed, args.cell_m = (saved[k] for k in ('scene','model','seed','cell_m'))
        args.episodes, args.episodes_dir, args.scenes_dir = len(saved['episodes']), paths['episodes_dir'], paths['scenes_dir']
        args.detector = next((d for d in DETECTORS if (root/d).exists()), 'yolo')
    else:
        root = (args.output or REPO/'runs'/f'gt_{args.detector}_{args.scene_id}_{args.seed}_{args.episodes}').expanduser().resolve()
    if not re.fullmatch('[A-Za-z0-9_-]+',args.scene_id) or args.episodes < 1 or args.seed < 0 or not .05 <= args.cell_m <= 1:
        p.error('Use a scene key, positive episode count, non-negative seed and a grid between 0.05 and 1 m')
    ds = MP3DDataset(args.episodes_dir, args.scenes_dir, protocol_for('v1'), full=False, scenes=[args.scene_id])
    if (args.analyze_only or args.replay_worker) and not (root/'manifest.json').is_file():
        raise ValueError(f'No frozen benchmark at {root}')
    root.mkdir(exist_ok=True, parents=True)
    with (root/'.driver.lock').open('a') as lock:
        if not args.replay_worker:  # a software-render subprocess of the process that owns this lock
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (root/'manifest.json').exists() and any((root/a).exists() for a in ('gt', *DETECTORS)):
            raise ValueError('Refusing to adopt existing arms without a frozen manifest')
        manifest, grid = prepare(args, ds, root)
        freeze(root/'input_paths.json', dict(episodes_dir=str(ds.episodes_dir), scenes_dir=str(ds.scenes_dir)))
        print(f'{args.episodes} matched starts frozen: {root}/manifest.json', flush=True)
        if args.prepare_only:
            return
        checked = {}
        for arm in ('gt', args.detector):  # validate all GT rows/recordings before the detector arm is allowed to start
            finished = (root/arm/'summary.json').is_file() and read(root/arm/'run.json').get('finished_utc')
            if not args.analyze_only and not args.replay_worker and not finished:
                launch(root, arm, manifest, ds)
            checked[arm] = checked_arm(root, arm, manifest)
        analyze(root, ds, manifest, grid, checked, args.detector, args.allow_source_diff)
        print(f'Report: {root}/analysis/report.md', flush=True)


if __name__ == '__main__':
    main()
