"""Re-run the direct ASCENT actor on identical actions. Never score a forced path as a live run."""
from __future__ import annotations

import argparse
import csv
import gc
from importlib import import_module
import os
from pathlib import Path

import requests

from sparx_agency.core.planning.objnav.types.actions import DiscreteAction
from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.entrypoint import gpu_gate
from sparx_agency.tasks.planning.objnav_benchmark_runtime.inference_trace import trace_action
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.comparison import (
    compare_frames, integrated, recordings)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.environment import AscentEnv
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.oracle import ReferenceActor
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.pipeline import NativePipeline
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.reference import checkout, load_reference
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import read, require, save
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.dataset import MP3DDataset
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import MP3D_V1
from sparx_agency.tasks.planning.objnav_benchmark_runtime.preset_services import check_ascent_services
from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.llm import public_service_url


def _timeline(args, scene):
    """Fresh integrations on fixed poses; substitute recorded actions only for navigation of the simulator."""
    with args.timeline.open() as file:
        rows = [row for row in csv.DictReader(file) if row['side'] == 'ASCENT']
    require(rows and [int(r['t']) for r in rows] == list(range(len(rows))), 'Invalid ASCENT timeline')
    protocol = MP3D_V1.with_ascent_runtime()
    dataset = MP3DDataset(args.episodes_dir, args.scenes_dir, protocol, full=False, scenes=[scene])
    pipeline = NativePipeline(args)
    env = AscentEnv(dataset, protocol, seed=0)
    frames, deviations = [], []
    try:
        episode, obs = env.reset(args.episode_id)
        active = env._simulator.active
        pipeline.reset(episode)
        for t, row in enumerate(rows):
            with trace_action(None) as audit:
                update = pipeline.step(obs)
            recorded = DiscreteAction[row['video_action']]
            proposed = recorded if update.action is None else update.action
            pipeline.emitted(proposed)
            frames.append(integrated(update.trace, audit['http'], proposed.name))
            if recorded != proposed:
                deviations.append(dict(step=t, recorded=recorded.name, proposed=proposed.name))
            obs = env.step(recorded)
    finally:
        env.close()
    return frames, [row['video_action'] for row in rows], deviations, active


def _cases(args, receipt, service):
    if args.timeline:
        scene = args.episode_id.split('/')[0]
        frames, actions, delta, active = _timeline(args, scene)
        gc.collect()
        import_module('torch').cuda.empty_cache()
        yield args.episode_id, frames, actions, delta, active
        return
    manifest = read(args.run / 'run.json')
    cfg = manifest['config']
    method = cfg['method']
    require(cfg['protocol_id'] == MP3D_V1.with_ascent_runtime().protocol_id and
            method['ascent_runtime'] == receipt and method['target_closing']['method'] == 'ascent',
            'Incompatible runtime or closing method')
    require(all(method[k] == service[k] for k in ('detector', 'segmenter', 'blip2', 'ram')),
            'The recorded model identity changed')
    ids = cfg['selected_episode_ids']
    require(len({eid.split('/')[0] for eid in ids}) == 1, 'Compare one scene worker at a time')
    require(not manifest.get('resumes'), 'Compare uninterrupted actor lifetimes separately')
    if args.committed_prefix is not None:
        require(not manifest.get('finished_utc') and 0 < args.committed_prefix < len(ids),
                'Prefix verification is only for an interrupted run')
        ids = ids[:args.committed_prefix]
    for eid, frames in recordings(args.run, ids):
        active = cfg.get('navmesh_by_scene', {}).get(eid.split('/')[0], {}).get('active')
        yield eid, frames, [frame['action'] for frame in frames], [], active


def run(args):
    gpu_gate(args)
    root = checkout()
    _, _, receipt = load_reference(root)
    args.detector_url = public_service_url(args.detector_url)
    health = requests.get(args.detector_url + '/health', timeout=10)
    health.raise_for_status()
    service = health.json()
    require(all(service[k] == receipt[k] for k in ('packages', 'source')), 'Wrong native server')
    check_ascent_services(service, 0.4)
    args.output.mkdir(parents=True, exist_ok=False)
    summary = dict(runtime=receipt, service=service, input=str(args.timeline or args.run),
                   scope='fixed actions; RPT supplies exploration including non-target camera and stair movement',
                   inference='shared native model host', episodes={})
    if args.run:
        cfg = read(args.run / 'run.json')['config']
        summary.update(source_sha256=cfg['source_sha256'], committed_prefix=args.committed_prefix,
                       selected_episodes=len(cfg['selected_episode_ids']))
    reference = None
    try:
        for eid, frames, actions, delta, active in _cases(args, receipt, service):
            scene = eid.split('/')[0]
            filename = eid.replace('/', '_')
            save(args.output / (filename + '.integrated.json'), frames)
            if reference is None:
                reference = ReferenceActor(root, args.detector_url, args.scenes_dir, args.episodes_dir, scene)
                summary['reference_simulation'] = reference.active
            upstream = reference.replay(eid, actions)
            save(args.output / (filename + '.reference.json'), upstream)
            result = compare_frames(frames, upstream)
            result['simulation_match'] = None if active is None else active == reference.active
            result['timeline_action_differences'] = delta
            summary['episodes'][eid] = result
            save(args.output / 'comparison.json', summary)
            print(eid, result, flush=True)
    finally:
        if reference is not None:
            reference.lab.close()
    require(summary['episodes'], 'No cases compared')
    return int(any(row['mismatches'] or row['simulation_match'] is not True or row['timeline_action_differences']
                   for row in summary['episodes'].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--run', type=Path, help='Single-scene worker with MP3D_ACTION_TRACE=1')
    source.add_argument('--timeline', type=Path, help='Fixed-action chair investigation timeline.csv')
    parser.add_argument('--committed-prefix', type=int, help='Exact number of complete rows in an interrupted worker')
    parser.add_argument('--episode-id', default='8194nk5LbLH/000113', help='Timeline episode, not a row selector')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--detector-url', default='http://127.0.0.1:18093')
    parser.add_argument('--allow-shared-gpu', action='store_true')
    parser.set_defaults(gpu_device=0)
    for option in ('scenes', 'episodes'):
        default = os.environ.get(f'MP3D_{option.upper()}_DIR')
        parser.add_argument(f'--{option}-dir', default=default, required=not default, type=Path)
    args = parser.parse_args()
    if args.committed_prefix is not None and not args.run:
        parser.error('--committed-prefix requires --run')
    args.scenes_dir = args.scenes_dir.resolve(strict=True)
    args.episodes_dir = args.episodes_dir.resolve(strict=True)
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
