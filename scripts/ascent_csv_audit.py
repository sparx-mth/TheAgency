"""Post-run action replay, with evaluator-only labels. Never invokes a navigation policy."""
import argparse
import gzip
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import re

import cv2
import numpy as np

from scripts import mp3d_conversion_report as report
from scripts.ascent_csv_pairs import DATA, ROOT, guard, read, read_lines, require, save
from sparx_agency.core.planning.objnav.types.actions import ALL_ACTIONS, DiscreteAction
from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.simulator import HabitatRGBDSimulator
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.dataset import MP3DDataset
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.env import MP3DEnv
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_diagnostics import POSE_FIELDS, check_pose, recording
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import protocol_for


def reference_steps(folder):
    pattern = (r'Env: 0 \| Step: (\d+) \| Floor_step: (\d+) \| Mode: (.*?) '
               r'\| Stair_flag: (.*?) \| Action: (\d+)')
    lines = re.findall(pattern, (folder/'run.log').read_text())
    rows = [dict(step=int(i), action=ALL_ACTIONS[int(a)].name, phase=mode, floor_step=int(floor), stairs=flag)
            for i, floor, mode, flag, a in lines]
    require([r['step'] for r in rows] == list(range(len(rows))), 'Missing ASCENT decision')
    if (folder/'decisions.jsonl').exists():
        raw = read_lines(folder/'decisions.jsonl')
        outcomes = read_lines(folder/'outcomes.jsonl')
        require(len(raw) == len(outcomes) == len(rows), 'Observation/action length mismatch')
        for row, d, o in zip(rows, raw, outcomes):
            require(d['step'] == o['step'] == row['step'] and
                    d['action'] == o['action'] == int(DiscreteAction[row['action']]), 'Reference action mismatch')
            row.update(detected=d['detected'], measured_after_m=o['distance'])
    return rows


def current_steps(folder):
    trace = folder/'steps.jsonl'
    raw = trace.read_bytes() if trace.exists() else gzip.decompress((folder/'steps.jsonl.gz').read_bytes())
    require(hashlib.sha256(raw).hexdigest() == read(folder/'trace_summary.json')['steps_sha256'], 'Trace hash')
    for line in raw.splitlines():
        event = json.loads(line)
        method = event['method']
        close = method.get('target_closing') or {}
        trace = close.get('trace') or {}
        if trace.get('step') != event['step']:
            trace = {}
        boxes = [b for b in trace.get('boxes', []) if b.get('drop') != 'label']
        cmd = (event.get('command') or {}).get('info', {})
        yield dict(step=event['step'], action=event['decision']['action'], source_pose=event['pose'],
                   phase=cmd.get('kind') or method.get('state') or 'search', boxes=boxes,
                   status=close.get('phase'), locked=close.get('locked'), track=close.get('track_id'),
                   score=close.get('match_score'), range_m=close.get('range_m'), seen=close.get('last_seen_step'),
                   checked=close.get('checked_view'), bbox=close.get('bbox'), stop=trace.get('stop'),
                   takeover=trace.get('takeover'), verification=trace.get('verification'), release=trace.get('release'))


def inspect_box(ids, box, goal_ids, names):
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    region = ids[max(y0, 0):y1, max(x0, 0):x1]
    if not region.size:
        return {}
    labels, counts = np.unique(region, return_counts=True)
    top = int(labels[counts.argmax()])
    return dict(goal_pixels=int(np.isin(region, goal_ids).sum()), area=int(region.size),
                largest_id=top, largest_label=names.get(top, 'unlabelled'), largest_pixels=int(counts.max()))


def replay(dataset: MP3DDataset, k: str, arm: str, rows: list, expected: dict, source: Path, out: Path):
    """Replay all six Habitat actions, including camera turns. Write only pre-action observations."""
    protocol = dataset.protocol
    row = dataset.episodes[k]
    goal_ids = sorted(dataset.goal_instances(row.scene_key)[row.category])
    sim = HabitatRGBDSimulator(protocol.camera(), protocol.actions(), protocol.agent_radius_m,
                              protocol.allow_sliding, height_m=protocol.agent_height_m, navmesh=protocol.navmesh,
                              depth_holes=protocol.depth_holes(), semantic=True,
                              scene_dataset_config=dataset.semantic_scene_dataset_config())
    env = MP3DEnv(dataset, protocol, 17, simulator=sim)
    frames = out/arm
    frames.mkdir()
    try:
        _, obs = env.reset(k)
        names = sim.semantic_objects('raw')
        require(set(goal_ids).issubset(names), 'Goal IDs absent from the loaded scene')
        for i, r in enumerate(rows):
            require(i == r['step'] == obs.step and not env.episode_over, (k, i))
            pose = asdict(obs.pose)
            if arm == 'ours':
                check_pose([pose[t] for t in POSE_FIELDS], [r['source_pose'][t] for t in POSE_FIELDS])
            diag = env.evaluation_diagnostics()
            ids = sim.last_semantic
            visible = np.isin(ids, goal_ids)
            r.update(pose=pose, dtg_m=diag['distance_to_goal_m'], path_m=diag['path_length_m'],
                     goal_pixels=int(visible.sum()), collisions=diag['collisions'])
            if r.get('seen') == i and r.get('bbox'):
                r['track_region'] = inspect_box(ids, r['bbox'], goal_ids, names)
            for b in r.get('boxes', []):
                b['region'] = inspect_box(ids, b['bbox'], goal_ids, names)
            png = frames/f'{i:04d}.png'
            if arm == 'ascent' and 'measured_after_m' in r:
                # Compare the sensor stream to the replay. The display uses the real captured frame.
                live = cv2.imread(str(source/'frames'/f'{i:04d}-view.png'))
                require(live is not None and live.shape == obs.rgb.shape, 'Missing ASCENT view')
                r['rgb_mae'] = float(cv2.absdiff(live, obs.rgb[:, :, ::-1]).mean())
                png.symlink_to((source/'frames'/f'{i:04d}-overlay.png').resolve())
            else:
                require(cv2.imwrite(str(png), obs.rgb[:, :, ::-1]), png)
            obs = env.step(DiscreteAction[r['action']])
            if 'measured_after_m' in r:
                delta = abs(env.evaluation_diagnostics()['distance_to_goal_m'] - r['measured_after_m'])
                r['replay_distance_error_m'] = delta
                require(delta < .01, (k, i, 'reference distance drift', delta))
        result = env.measure()
        require(result.success == bool(expected['success']) and result.steps == expected['steps'] and
                result.stop_called and rows[-1]['action']=='STOP', f'{k} {arm} STOP/result mismatch')
        require(abs(result.final_distance_to_goal_m-expected['distance']) < .001 and
                abs(result.native_metrics['spl']-expected['spl']) < .001,
                (k,arm,'Score drift',result.native_metrics,expected))
        print(k, arm, len(rows), result.native_metrics, flush=True)
        save(out/f'{arm}.json', rows)
        near = min(rows, key=lambda r:r['dtg_m'])
        return dict(**expected, path_m=result.path_length_m, best_m=near['dtg_m'], best_step=near['step'],
                    start_m=rows[0]['dtg_m'], zone_steps=[r['step'] for r in rows if r['dtg_m'] < .1],
                    max_dtg_error=max((r['replay_distance_error_m'] for r in rows if 'replay_distance_error_m' in r), default=None),
                    max_rgb_mae=max((r['rgb_mae'] for r in rows if 'rgb_mae' in r), default=None),
                    phases=dict(Counter(r['phase'] for r in rows)), peak_pixels=max(r['goal_pixels'] for r in rows),
                    visible_1000px=sum(r['goal_pixels']>=1000 for r in rows), collisions=rows[-1]['collisions'])
    finally:
        env.close()


def pair(k, source, rec, compact, output):
    scene, num = k.split('/')
    dataset = MP3DDataset(DATA/'objectnav/mp3d/v1/val', DATA/'scene_datasets', protocol_for('v1'),
                          full=False, scenes=[scene])
    start = dataset.episodes[k]
    a = read(source/'metrics.json')
    o = read(rec/'metrics.json')
    identity = read(source/'identity.json')
    rot = identity['rotation']
    require(k == identity['episode_id'] == o['episode_id'] and start.category == o['target_category'] == identity['target']
            and np.allclose(start.start_position, identity['position'], rtol=0, atol=1e-5)
            and np.allclose(start.start_rotation_wxyz,[rot[3],*rot[:3]],rtol=0,atol=1e-5), 'Different starts')
    require(a['success']==1 and not o['success'] and not o.get('agent_error') and o['stop_called'], 'Not a pair')
    out = output/f'{scene}_{num}'
    out.mkdir()
    ref_rows = reference_steps(source)
    ours = list(current_steps(rec))
    left = replay(dataset, k, 'ascent', ref_rows,
                  dict(steps=int(a['num_steps']), distance=a['distance_to_goal'], spl=a['spl'], success=True), source, out)
    right = replay(dataset, k, 'ours', ours,
                   dict(steps=o['steps'], distance=o['distance_to_goal_m'], spl=o['spl'], success=False), rec, out)
    check_pose([ref_rows[0]['pose'][t] for t in POSE_FIELDS], [ours[0]['pose'][t] for t in POSE_FIELDS])
    require(abs(left['start_m'] - right['start_m']) < .001, 'Different initial distances')
    closing = o['agent_info']['policy']['target_closing']
    clip, = (source/'video' if (source/'video').exists() else source).glob('*.mp4')
    summary = dict(key=k, target=start.category, ref_clip=str(clip), our_clip=str(rec/'video.mp4'),
                   ascent=left, ours=right, close=closing, audit=compact, live_reference=identity['new_reference'])
    save(out/'pair.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    output = parser.parse_args().output
    guard()
    valid = set((ROOT/'selection/failed_698_ids.txt').read_text().splitlines())
    refs = {read(m.with_name('identity.json'))['episode_id']:m.parent
            for m in (ROOT/'ascent').glob('*/*/*/metrics.json') if read(m)['success']}
    rows = {}
    for run in sorted((ROOT/'latest').glob('*/run')):
        receipt = read(run.parent/'receipt.json')
        require(receipt['revision'] == (ROOT/'provenance/ours-revision.txt').read_text().strip() and
                receipt['block']=='cognav_cc' and receipt['sam']=='native' and receipt['agreement']=='off', 'Stale trial')
        for k, c in report.records(run, data=DATA).items():
            require(k in refs and k in valid and k not in rows, k)
            rows[k] = recording(run/k.split('/')[0], k), c
    selected = [k for k, (_, c) in rows.items() if not c['success']]
    require(len({k.split('/')[0] for k in selected})==len(selected)==5, f'Need more pairs: {selected}')
    output.mkdir(parents=True)
    save(output/'measured.json', {k:c for k, (_, c) in rows.items()})
    results = [pair(k, refs[k], *rows[k], output) for k in selected]
    save(output/'pairs.json', results)


if __name__ == '__main__':
    main()


