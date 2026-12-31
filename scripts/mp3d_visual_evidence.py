"""Offline evidence export for the frozen MP3D 0.3.1 campaign. Never runs an agent or Git."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Dict

from sparx_agency.core.common.file_digest import sha256_of
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import multifloor_report as report
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.supervise_visual import (
    MODEL, PRIMARY, SCENES, SIM, TOTAL, check_config)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import read, save
from sparx_agency.tasks.planning.objnav_benchmark_runtime.provenance import source_fingerprint

METRICS = ('episode_id', 'scene_id', 'target_category', 'steps', 'termination', 'stop_called',
           'success', 'spl', 'soft_spl', 'distance_to_goal_m', 'shortest_path_m', 'path_length_m', 'wall_s')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_trace(folder, row):
    key = row['episode_id']
    trace = read(folder / 'trace_summary.json')
    require(trace['episode_id'] == key and not trace['transport_errors'], f'{key}: trace or transport error')
    require(sum(trace['actions'].values()) == row['steps'] and 0 < row['steps'] <= 500, f'{key}: actions')
    actual, expected = Counter(trace['actions']), Counter(row['action_counts'])
    require(all(actual[k] == expected[k] for k in actual.keys() | expected.keys()), f'{key}: action counts')
    require(read(folder / 'evaluation.json')['episode_id'] == key, f'{key}: evaluator')
    for name in ('episode.json', 'metrics.json', 'map_journal.npz', 'trajectory.csv'):
        require((folder / name).stat().st_size > 0, f'{key}: empty {name}')
    checksum = hashlib.sha256()
    count = 0
    with gzip.open(folder / 'steps.jsonl.gz', 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            count += block.count(b'\n')
            checksum.update(block)
    require(checksum.hexdigest() == trace['steps_sha256'] and count == row['steps'], f'{key}: corrupt trace')
    return trace


def check_worker(folder, expected, source, model, primary):
    info = read(folder / 'run.json')
    cfg = info['config']
    check_config(cfg, primary, model['digest'])
    require(info['finished_utc'] and cfg['source_sha256'] == source, f'{folder}: source or finish')
    require(all(cfg[k] == v for k, v in expected.items()), f'{folder}: drift from preflight')
    require(cfg['starts_validated'] and not cfg['excluded_unreachable_episode_ids']
            and cfg['published_geodesic_agreement']['accepted'], f'{folder}: start validation')
    require(cfg['recording']['frontier_clusters'] and not cfg['recording']['video'], f'{folder}: recording')
    scene = folder.parent.name
    settings = cfg['navmesh_by_scene'][scene]['settings']
    for field, value in (('agent_radius', .18), ('agent_height', .88)):
        require(math.isclose(settings[field], value, abs_tol=1e-7), f'{scene}: {field}')
    return cfg


def metrics(row):
    key = row['episode_id']
    require(row['agent_error'] is None and row['split'] == 'val', f'{key}: agent error or wrong split')
    distance = row['distance_to_goal_m']
    success = row['stop_called'] and distance is not None and distance < .1
    require(row['success'] == success, f'{key}: STOP scoring')
    return {k: row[k] for k in METRICS}


def read_shards(out, plan, expected, source, model):
    primary = out.name == 'F'
    index, totals, calls = {}, Counter(), Counter()
    for shard in plan['shards']:
        folder = out / shard['scene'] / ('shard_%d' % shard['index'])
        cfg = check_worker(folder, expected, source, model, primary)
        totals['within_1mm'] += cfg['published_geodesic_agreement']['within_1mm']
        require(len(cfg['selected_episode_ids']) == shard['episodes'], f'{folder}: wrong selection size')
        recordings: Dict[str, Path] = report.recordings_by_episode(folder)
        ids = []
        with (folder / 'episodes.jsonl').open() as journal:
            for line in journal:
                row = json.loads(line)
                key = row['episode_id']
                require(key not in index and key in recordings, f'{key}: duplicate or missing recording')
                trace = verify_trace(recordings[key], row)
                ids.append(key)
                calls.update(trace['calls'])
                totals['actions'] += row['steps']
                totals['recovered_retries'] += len(trace['recovered_retries'])
                index[key] = dict(metrics(row), shard=shard['index'], trace_sha256=trace['steps_sha256'])
        require(ids == cfg['selected_episode_ids'], f'{folder}: missing or reordered scores')
    require(all(calls[route] for route in ('/detect/scoped', '/segment', '/api/chat')), 'Missing live inference')
    require(bool(calls['/stairs']) == primary, 'Wrong RedNet traffic for arm')
    return index, dict(totals), dict(calls)


def check_merged(out, expected_ids, index, summary):
    require(set(index) == set(expected_ids) and len(index) == TOTAL, 'Wrong published selection')
    seen = set()
    for path in out.glob('*/episodes.jsonl'):
        with path.open() as journal:
            for line in journal:
                row = metrics(json.loads(line))
                key = row['episode_id']
                require(key not in seen and all(index[key][k] == v for k, v in row.items()), f'{key}: merge')
                seen.add(key)
    require(seen == set(index), 'Missing merged rows')
    for key, field in [('success_rate', 'success'), ('spl', 'spl'), ('soft_spl', 'soft_spl')]:
        measured = mean(row[field] for row in index.values())
        require(math.isclose(measured, summary['overall'][key], abs_tol=1e-12), f'Wrong aggregate: {key}')


def export_arm(root, name, dest, expected_ids, source):
    out, support = root / name, root / 'support' / name
    status = read(support / 'status.json')
    require(status['phase'] == 'validated' and status['errors'] == 0 and status['episodes'] == TOTAL,
            f'{name}: no validation receipt')
    summary, plan = read(out / 'campaign_summary.json'), read(out / 'shard_plan.json')
    require(summary['complete'] and summary['episodes'] == plan['episodes'] == TOTAL
            and summary['scenes_with_rows'] == len(plan['scenes']) == SCENES, f'{name}: incomplete')
    expected, model = read(support / 'preflight.json'), read(support / 'model.json')
    rows, totals, calls = read_shards(out, plan, expected, source, model)
    check_merged(out, expected_ids, rows, summary)
    dest.mkdir()
    with (dest / 'episodes.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=[*METRICS, 'shard', 'trace_sha256'], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows[key] for key in expected_ids)
    for path in (out / 'campaign_summary.json', out / 'campaign_metrics.csv', support / 'admission.json',
                 support / 'model.json', support / 'report.json', out / 'gpu_plan.json', out / 'shard_plan.json'):
        text = path.read_text().replace(str(root), '$RUN').replace(str(Path.home()), '$HOME')
        (dest / path.name).write_text('\n'.join(line.rstrip() for line in text.splitlines()).rstrip() + '\n')
    data = dict(preset=PRIMARY if name == 'F' else 'ascent', runtime=expected['runtime'],
                method_sha256=report.digest(expected['method']), seed=expected['seed'], model=model, calls=calls,
                source=source, unique_ids=len(rows), shards=len(plan['shards']), counts=totals,
                successes=sum(row['success'] for row in rows.values()), overall=summary['overall'])
    save(dest / 'audit.json', data)
    return data


def export(root, destination, names):
    ids = read(root / 'support/selection.json')
    require(len(ids) == len(set(ids)) == TOTAL, 'Expected 2,195 distinct published IDs')
    source = source_fingerprint(root / 'source/sparx_agency')
    destination.parent.mkdir(parents=True, exist_ok=True)
    require(not destination.exists(), 'Refusing to overwrite evidence')
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / 'results'
        stage.mkdir()
        audits = {name: export_arm(root, name, stage / name, ids, source) for name in names}
        require(all(a['model'] == audits['F']['model'] for a in audits.values()), 'VLM changed between arms')
        data = report.report([(name, root / name) for name in names], resamples=10000)
        require(data['episodes'] == TOTAL and not any(data['errors'].values()), 'Report validation failed')
        save(stage / 'report.json', data)
        markdown = report.render(data)
        if len(names) == 1:
            markdown = markdown.replace('Paired MP3D:', 'Single-arm MP3D:', 1)
        (stage / 'report.md').write_text(markdown)
        save(stage / 'provenance.json', dict(base=(root / 'support/base.txt').read_text().strip(), source=source,
                                             model=MODEL, habitat_sim=SIM, arms=audits, seed=17))
        save(stage / 'checksums.json', {p.relative_to(stage).as_posix(): sha256_of(p)
                                        for p in sorted(stage.rglob('*')) if p.is_file()})
        stage.rename(destination)
        for name, audit in audits.items():
            print(name, audit['unique_ids'], audit['successes'], audit['overall'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--paired', action='store_true')
    args = parser.parse_args()
    export(args.root.resolve(), args.destination.resolve(), ['A', 'F'] if args.paired else ['F'])
