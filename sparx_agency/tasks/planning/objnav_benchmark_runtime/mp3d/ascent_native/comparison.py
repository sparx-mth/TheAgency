"""Exact target-path comparison. Absence of evidence is not a passing comparison."""
from __future__ import annotations

from collections import Counter
import gzip
import json

from sparx_agency.tasks.planning.objnav_benchmark_runtime.inference_trace import ASCENT_ROUTES
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import read, require
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_diagnostics import recording


def exchanges(events):
    """Retain request order, real model inputs and full replies, excluding wall time/port."""
    stages = dict(wire=[], proposals=[], sam=[], tags=[], itc=[])
    for event in events:
        path = event['path']
        if path not in ASCENT_ROUTES:
            continue  # Never use the frontier VLM's traffic in this comparison.
        require(event.get('status') == 200 and 'server_inputs' in event,
                f'{path}: missing server evidence; use --audit-inputs and MP3D_ACTION_TRACE=1')
        inputs = event['server_inputs']
        require(inputs['decoded']['sha256'] == event['decoded_sha256'], 'Server decoded a different image')
        require(path == '/ram' or inputs['tensor'] is not None, f'{path}: missing network input')
        stages['wire'].append(dict(path=path, jpeg=event['jpeg_sha256'], **inputs))
        dest = {'/dfine': 'proposals', '/gdino': 'proposals', '/mobile_sam': 'sam',
                '/blip2itm': 'itc', '/ram': 'tags'}[path]
        stages[dest].append(dict(path=path, inputs=event['inputs'], outputs=event['outputs']))
    require(len(stages['itc']) == 1, 'Expected one BLIP-2 call per observation')
    require(not stages['proposals'] or [p['path'] for p in stages['proposals']] in (
        ['/dfine', '/gdino'], ['/dfine', '/gdino', '/gdino']), 'Incomplete detector evidence')
    return stages


def integrated(trace, http, action):
    """Read post-converter action and actual native state, not the dashboard annotations."""
    wire = exchanges(http)
    det = trace['detector']
    require(det['skipped'] == (not wire['proposals']), 'Missing detector calls')
    require(len(wire['sam']) == len(trace['segmentation']), 'Missing mask evidence')
    require(trace['native_action'] == action or (trace['native_action'] is None and trace['delegated']),
            'An action was changed after native authorization')
    verification = trace['verification']
    reads = []
    if verification is not None:
        # Older diagnostic journals recorded the previous score and multiplicity only.
        reads = verification.get('reads', [verification['score']] * verification['checks'])
        require(len(reads) == verification['checks'] and verification['capture_step'] == trace['step'] - 1,
                'Verification score reads or source frame do not match')
    return dict(**wire, step=trace['step'], rgb=det['rgb'], sensors=trace['sensors'],
                filtered_depth=trace['filtered_depth'], transform=trace['camera_to_episode'],
                targets=det['targets'], masks=trace['segmentation'], memory=trace['memory'],
                floor=[trace['floor'], trace['floor_step']], before_navigation=trace.get('before_navigation'),
                goal=trace.get('goal_xy'), distance=trace['range_m'], pointnav=trace['pointnav'],
                blip=trace['blip_itc'], reads=reads,
                confirmed=trace['confirmed'], approaching=trace['approaching'], approach_steps=trace.get('approach_steps'),
                rejection=trace.get('rejection'), delegated=trace['delegated'], mode=trace['mode'],
                action=action, stop=action == 'STOP',
                **({'exploration_proposal': trace['exploration_proposal']} if 'exploration_proposal' in trace else {}))


def recordings(root, ids):
    """A new process per worker, not per episode: both RNGs and the actor have a lifetime."""
    outcomes = [json.loads(line) for line in (root / 'episodes.jsonl').read_text().splitlines()]
    require(ids and [r['episode_id'] for r in outcomes] == ids, 'Incomplete or reordered run')
    for row in outcomes:
        folder = recording(root, row['episode_id'])
        require(not row['agent_error'] and read(folder / 'episode.json')['episode_id'] == row['episode_id'],
                'Agent error or mismatched recording')
        path = folder / 'steps.jsonl'
        with (path.open() if path.is_file() else gzip.open(path.with_suffix('.jsonl.gz'), 'rt')) as handle:
            steps = [json.loads(line) for line in handle]
        require(steps and len(steps) == row['steps'], 'Missing step evidence')
        frames = []
        for step, data in enumerate(steps):
            trace = data['method']['target_closing']['trace']
            require(step == data['step'] == trace['step'], 'Reordered steps')
            frames.append(integrated(trace, data['audit']['http'], data['decision']['action']))
        yield row['episode_id'], frames


def compare_frames(actual, reference):
    """Report every differing frame per field, including action and STOP independently."""
    require(len(actual) == len(reference) > 0, 'Unequal or empty streams')
    mismatches = {}
    calls = Counter()
    for step, (ours, theirs) in enumerate(zip(actual, reference)):
        optional = {'exploration_proposal'}
        require(ours.keys() - optional == theirs.keys() - optional and ours['step'] == theirs['step'] == step,
                'Trace schema or order differs')
        for field in ours.keys() | theirs.keys():
            if ours.get(field) != theirs.get(field):
                mismatches.setdefault(field, []).append(step)
        calls.update(exchange['path'] for exchange in ours['wire'])
    return dict(frames=len(actual), mismatches=mismatches, calls=dict(calls),
                target_steps=[f['step'] for f in actual if f['mode'] == 'navigate'],
                exploration_steps=[f['step'] for f in actual if f['delegated']],
                checks=[(f['step'], f['reads']) for f in actual if f['reads']],
                releases=[(f['step'], f['rejection']) for f in actual if f['rejection']],
                stops=[f['step'] for f in actual if f['stop']])
