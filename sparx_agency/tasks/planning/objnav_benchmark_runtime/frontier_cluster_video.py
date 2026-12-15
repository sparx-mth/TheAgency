"""Export an exact live-frontier recording to per-decision PNGs, ID masks, and a matching H.264 video.

python -m sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_cluster_video RECORDING --output OUT
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from sparx_agency.core.mapping.topology.frontier_split import FRONTIER_SIDES
from sparx_agency.tasks.planning.objnav_benchmark_runtime.floor_panels import replay_journal
from sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_cluster_panel import ClusterPanel, id_palette
from sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_decision_trace import FrontierDecisionTrace, terminal_context
from sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_score_distribution import score_events
from sparx_agency.tasks.planning.objnav_benchmark_runtime.recording import VideoSink
from sparx_agency.tasks.planning.objnav_benchmark_runtime.review_recording import MapAtStep

DIRECTIONS = ('E', 'W', 'N', 'S')  # FRONTIER_SIDES, in the ENU map
FILES = ('frames', 'cell_masks', 'frontier_clusters.mp4', 'frontier_clusters.encoder.log',
         'frame_index.jsonl', 'merge_steps.csv', 'vlm_scores.csv', 'planner_decisions.csv', 'diagnostic.json')


def _read(path):
    return json.loads(path.read_text())


def _png(path, pixels):
    if not cv2.imwrite(str(path), pixels, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise OSError('could not write ' + str(path))


def _part_facings(cells, sizes, dark):
    """Descriptive outward normals, not a reconstruction of how the registry assigned an ID."""
    h, w = dark.shape
    counts = []
    for flat in np.split(cells, np.cumsum(sizes)[:-1]):
        ys, xs = np.divmod(flat, w)
        votes = {}
        for label, (dx, dy) in zip(DIRECTIONS, FRONTIER_SIDES):
            x, y = xs+dx, ys+dy
            ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            votes[label] = int(dark[y[ok], x[ok]].sum())
        counts.append(votes)
    modes = [''.join(k for k in DIRECTIONS if v[k] == max(v.values()) and v[k]) or '-' for v in counts]
    return counts, modes


def decode_frame(row, maps):
    geo = row.get('frontier_geometry')
    if not geo or geo['schema'] != 'live-frontier-cells/1':
        raise ValueError('record with --record-frontier-clusters; centroid-only traces cannot supply exact cells')
    step, floor = row['step'], geo['floor_id']
    if (floor != row['method']['floor_id'] or floor not in maps.floor_ids or geo['shape'] != list(maps.shape)
            or not np.allclose(geo['origin'], maps.origin) or not math.isclose(geo['resolution_m'], maps.resolution)):
        raise ValueError(f'geometry/map identity mismatch at step {step}')
    slot = maps.slot_of(floor)
    grid, settled, _ = maps.at(step, floor)
    observed = replay_journal(maps.journal, slot, 'observed', step, maps.shape, -1)
    dark = (observed == -1) & (grid == -1) & ~settled
    mask = np.zeros(maps.shape, np.uint16)
    live = {n['id']:n for n in row['method']['search']['frontier_nodes']}
    if sorted(live) != sorted(r['id'] for r in geo['nodes']):
        raise ValueError(f'live IDs differ between the decision and geometry at step {step}')
    nodes = []
    for r in geo['nodes']:
        i, sizes = r['id'], r['part_sizes']
        cells = np.asarray(r['cells'], dtype=np.int64)
        if (not 0 <= i < 65535 or not sizes or min(sizes) <= 0 or len(sizes) != len(r['part_goals'])
                or not (cells.size == np.unique(cells).size == sum(sizes) == r['cell_count'])
                or cells.min() < 0 or cells.max() >= mask.size or mask.flat[cells].any()):
            raise ValueError(f'invalid or overlapping live cells at step {step}, ID {i}')
        mask.flat[cells] = i+1
        faces, dirs = _part_facings(cells, sizes, dark)
        n = live[i]
        nodes.append(dict(id=i, anchor_xy=n['anchor_xy'], xy=n['xy'], birth_step=r['birth_step'],
                          cell_count=cells.size, parts=len(sizes), part_sizes=sizes, part_goals=r['part_goals'],
                          face_counts=faces, part_directions=dirs, probability=n['probability'], state=n['state']))
    return observed, mask, nodes


def merge_row(step, n, previous):
    if n['parts'] == 1:
        return None
    old = previous.get(n['id'])
    if n['birth_step'] == step:
        event = 'born_multipart'
    elif old is None:
        event = 'reappeared_multipart'
    elif old != n['parts']:
        event = f'{old}_to_{n["parts"]}_parts'
    else:
        event = 'still_multipart'
    dirs = n['part_directions']
    distinct = {d for d, s in zip(dirs, n['part_sizes']) if d in DIRECTIONS and s >= 4}
    return dict(step=step, id=n['id'], event=event, live_cells=n['cell_count'], parts=n['parts'],
                part_sizes='/'.join(map(str, n['part_sizes'])), outward='/'.join(dirs),
                multidirectional=len(distinct) >= 2,
                probability='pending' if n['probability'] is None else n['probability'])


def _write_frame(dest, video, panel, observed, mask, nodes, pose, trail, metadata, *, terminal=False):
    step = metadata['step']
    name = f"{'terminal' if terminal else 'step'}_{step:06d}.png"
    image = panel.draw(observed, mask, nodes, pose, trail, **metadata, terminal=terminal)
    _png(dest/'frames'/name, image)
    _png(dest/'cell_masks'/name, mask)
    video.write(image)
    return name


def _export(recording, dest, fps):
    maps = MapAtStep(recording)
    if not maps.exact:
        raise ValueError('a per-step map_journal.npz is required')
    header = _read(recording/'episode.json')
    metrics = _read(recording/'metrics.json')
    run_path = recording.parent.parent/'run.json'
    model = _read(run_path)['config']['method']['llm_identity']['model'] if run_path.is_file() else 'model not recorded'
    policy = metrics['agent_info']['policy']
    trace = FrontierDecisionTrace(policy, model)
    with (recording/'steps.jsonl').open() as f:
        rows = [json.loads(s) for s in f]
    if ([r['step'] for r in rows] != list(range(metrics['steps'])) or not rows
            or header['episode_id'] != metrics['episode_id'] or metrics['agent_error']):
        raise ValueError('incomplete or inconsistent decision recording')
    with (recording/'trajectory.csv').open() as f:
        positions = list(csv.DictReader(f))
    if [int(v['step']) for v in positions] != list(range(len(rows)+1)):
        raise ValueError('missing or duplicated measured trajectory steps')
    bounds = _read(recording/'floor_panels.json')[0]['viewport_cells']
    active = [[n['id'] for n in r['method']['search']['frontier_nodes']] for r in rows]
    palette = id_palette(active)
    peak = max(map(len, active))
    panel = ClusterPanel(maps, bounds, palette, peak, max((len(s['order']) for s in trace.solves), default=0))
    (dest/'frames').mkdir()
    (dest/'cell_masks').mkdir()
    sink = VideoSink(dest/'frontier_clusters.mp4', fps, size=panel.size)
    trails, previous, count = {}, {}, 0
    merges, decisions = [], []
    try:
        with (dest/'frame_index.jsonl').open('w') as idx:
            for row, position in zip(rows, positions):
                step, floor, pose = row['step'], row['method']['floor_id'], row['pose']
                if any(not math.isclose(pose[k], float(position[k]), abs_tol=1e-8) for k in ('x', 'y', 'yaw')):
                    raise ValueError(f'decision/trajectory pose mismatch at {step}')
                observed, mask, nodes = decode_frame(row, maps)
                decision = trace.decision(row, nodes)
                decisions.append(dict(step=step, owner=decision['owner'], command_id=decision['selected_id'],
                                      command_p=decision['selected_p'], cached_id=decision['cached_id'],
                                      solve_number=decision['solve_number'], solve_step=decision['solve_step'],
                                      new_solve=decision['new_solve'], source=decision['source'], guarantee=decision['guarantee'],
                                      returned_order=json.dumps(decision['solver_order']),
                                      stored_order=json.dumps(decision['stored_order']), reason=decision['reason']))
                step_merges = [v for n in nodes if (v := merge_row(step, n, previous.get(floor, {}))) is not None]
                merges.extend(step_merges)
                previous = {floor: {n['id']:n['parts'] for n in nodes}}
                trail = trails.setdefault(floor, [])
                trail.append((pose['x'], pose['y']))
                meta = dict(step=step, floor=floor, episode=metrics['episode_id'], target=metrics['target_category'],
                            action=row['decision']['action'], decision=decision)
                name = _write_frame(dest, sink, panel, observed, mask, nodes, pose, trail, meta)
                idx.write(json.dumps(dict(**meta, png=name, terminal=False, pose=pose, nodes=nodes))+'\n')
                count += 1
            final = {k:float(positions[-1][k]) for k in ('x','y','yaw','z')}
            meta.update(step=len(rows), action=f"TERMINAL / {metrics['termination']}",
                        decision=terminal_context(meta['decision']))
            trail.append((final['x'], final['y']))
            name = _write_frame(dest, sink, panel, observed, mask, nodes, final, trail, meta, terminal=True)
            idx.write(json.dumps(dict(**meta, png=name, terminal=True, geometry_step=len(rows)-1, pose=final, nodes=nodes))+'\n')
    finally:
        sink.close()
    with (dest/'merge_steps.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['step','id','event','live_cells','parts','part_sizes','outward',
                                               'multidirectional','probability'])
        writer.writeheader()
        writer.writerows(merges)
    reply_stats = trace.finish()
    with (dest/'planner_decisions.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=decisions[0].keys())
        writer.writeheader()
        writer.writerows(decisions)
    with (dest/'vlm_scores.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['step','frontier_id','revision','views','returned_probability'])
        writer.writerows(sorted((e['step'], i, rev, len(e['frames']), e['probability'])
                                for i, rev, e in score_events(policy)))
    summary = dict(episode=metrics['episode_id'], target=metrics['target_category'], decisions=count,
                   frames=count+1, last_frame='terminal pose; geometry held from last decision', fps=fps,
                   size=panel.size, floor_ids=maps.floor_ids, viewport_cells=bounds,
                   grid_shape=list(maps.shape), origin_xy=list(maps.origin), resolution_m=maps.resolution,
                   occupancy='observed occupancy at each decision; fixed framing, north up',
                   masks='uint16 PNG, unchanged ENU grid row/column coordinates: 0=none, pixel value=persistent ID+1',
                   colors_rgb={i:c[::-1] for i,c in palette.items()}, max_active=peak,
                   unique_ids=len(palette), multipart_node_steps=len(merges),
                   multidirectional_node_steps=sum(m['multidirectional'] for m in merges),
                   merge_definition='Multiple extracted parts in one current ID; not fusion of historical IDs.',
                   outward_definition='Dominant cardinal face bordering observed, planning-unknown, unsettled cells per part; ties shown together.',
                   score_distribution=reply_stats, solver_calls=len(trace.solves),
                   fallback_calls=sum(s['source']=='fallback' for s in trace.solves),
                   frontier_command_steps=sum(d['command_id'] is not None for d in decisions),
                   steps_sha256=hashlib.sha256((recording/'steps.jsonl').read_bytes()).hexdigest(),
                   success=metrics['success'], spl=metrics['spl'])
    (dest/'diagnostic.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary


def _publish(dest, output, summary, refresh):
    if refresh:
        old = _read(output/'diagnostic.json')
        for key in ('episode','target','decisions','frames','grid_shape','origin_xy','resolution_m','steps_sha256'):
            if old.get(key) != summary[key] and not (key == 'steps_sha256' and key not in old):
                raise ValueError('refresh requires the same source recording: ' + key)
        for name in ('frames','cell_masks'):
            existing, new = output/name, dest/name
            if existing.is_symlink() or {p.name for p in existing.iterdir()} != {p.name for p in new.iterdir()}:
                raise ValueError('refusing to replace unrelated frame files in ' + str(existing))
        for mask in (dest/'cell_masks').iterdir():
            previous = cv2.imread(str(output/'cell_masks'/mask.name), cv2.IMREAD_UNCHANGED)
            if not np.array_equal(previous, cv2.imread(str(mask), cv2.IMREAD_UNCHANGED)):
                raise ValueError('frontier membership changed on refresh: ' + mask.name)
    for name in FILES:
        new = dest/name
        if refresh and new.is_dir():
            for path in new.iterdir():
                path.replace(output/name/path.name)
        else:
            new.replace(output/name)


def export(recording, output, fps=5, *, refresh=False):
    if type(fps) is not int or fps <= 0:
        raise ValueError('fps must be a positive integer')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not refresh and any((output/f).exists() for f in FILES):
        raise FileExistsError('refusing to overwrite an existing diagnostic export')
    with TemporaryDirectory(dir=output, prefix='.render-') as tmp:
        dest = Path(tmp)
        summary = _export(Path(recording), dest, fps)
        _publish(dest, output, summary, refresh)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fps', type=int, default=5)
    parser.add_argument('--refresh', action='store_true', help='Replace only a matching export, not the underlying recording')
    args = parser.parse_args()
    result = export(args.recording, args.output, args.fps, refresh=args.refresh)
    print(f"{result['episode']}: {result['decisions']} decisions, {result['frames']} PNG/video frames at {result['fps']} fps")
