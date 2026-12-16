"""Offline fixed-view acquisition controls. Never imported by the agent or scoring harness."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
from pathlib import Path

import numpy as np

from sparx_agency.tasks.mapping.scene_graph.serve.contract import encode_frame
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import require, save
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.dataset import MP3DDataset, xyzw_to_wxyz
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_diagnostics import ReferenceReplay
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import protocol_for


TARGETS = ('shower', 'seating', 'sink', 'chest_of_drawers', 'counter', 'plant', 'picture')
COMPETITOR = dict(shower='bathtub', seating='chair', sink='counter', chest_of_drawers='cabinet',
                  counter='table', plant='cushion', picture='tv_monitor')


def rank(key):
    """Select examples before detection, independent of outcomes. O(key length)."""
    return hashlib.sha256(('17/' + key).encode()).hexdigest()


def views(replay, scene, limit):
    """Sample distinct annotated objects at published training views only. O(objects log objects)."""
    env = replay.env
    replay.detector.set_episode_prompts(replay.source.vocabulary)
    bridge = env._simulator
    glb, navmesh = env._dataset.scene_assets(env._row)
    for category in sorted(set(TARGETS) | set(COMPETITOR.values())):
        goals = env._dataset.goals.get(scene + '.glb_' + category, ())
        order = sorted(goals, key=lambda g: rank(f"{scene}/{category}/{g['object_id']}"))
        for goal in order[:limit]:
            candidates = goal['view_points']
            if not candidates:
                continue
            first = int(rank(f"{scene}/{goal['object_id']}")[:8], 16) % len(candidates)
            for offset in range(len(candidates)):
                index = (first + offset) % len(candidates)
                published = candidates[index]['agent_state']
                try:
                    rotation = np.asarray(xyzw_to_wxyz(published['rotation']))
                except ValueError:
                    continue  # never use a non-unit annotation
                break
            else:
                continue
            # Rounded goal-view quaternions can fail Sim's squared-norm check.
            # Do not change the loader or any navigation episode's start.
            frame = bridge.reset(glb, navmesh, published['position'], rotation / np.linalg.norm(rotation), 17)
            obs = env._observation_from(frame)
            ids = set(map(int, np.unique(replay.source.lookup(obs.rgb))))
            painted = sorted(name for name, eligible in replay.goals.items() if ids & eligible)
            refs = defaultdict(list)
            for box in replay.detector.detect(obs.rgb):
                instance = replay.detector.last_instances_by_box[box.xyxy]
                for name, eligible in replay.goals.items():
                    if instance in eligible:
                        refs[name].append(box.xyxy)
            # A goal viewpoint is not itself evidence of visibility. Require a registered
            # detection for the focal object, including the existing on-object filter.
            if int(goal['object_id']) not in replay.detector.last_instances_by_box.values() or not refs[category]:
                continue
            yield obs.rgb, dict(scene=scene, focus=category, instance=int(goal['object_id']), view=index, skipped=offset,
                                eligible=sorted(replay.goals), painted=painted, refs=dict(refs))


def queries(index):
    """Pair positives with negative views from the same eligible categories. O(categories × views log views)."""
    for target in TARGETS:
        positive = [r for r in index if r['focus'] == target and r['refs'].get(target)]
        # No painted eligible instance at all. Never count tiny or filtered-out pixels as absence.
        negatives = [r for r in index if target in r['eligible'] and target not in r['painted']]
        negatives.sort(key=lambda r: (r['focus'] != COMPETITOR[target], rank(target + r['file'])))
        for role, rows in [('visible', positive), ('negative', negatives[:len(positive)])]:
            for row in rows:
                yield target, role, row


def main():
    """Render a new offline panel using Habitat Python on the software renderer. O(views × pixels)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('scenes', nargs='+')
    parser.add_argument('--data', type=Path, default=Path.home() / 'datasets')
    parser.add_argument('--objects', type=int, default=3)
    args = parser.parse_args()
    require(len(set(args.scenes)) == len(args.scenes) and args.objects > 0, 'Invalid selection')
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = protocol_for('v1').with_split('train')
    index = []
    for scene in args.scenes:
        ds = MP3DDataset(args.data / 'objectnav/mp3d/v1/train', args.data / 'scene_datasets',
                         protocol, full=False, scenes=[scene])
        replay = ReferenceReplay(ds, 17, -1)
        with closing(replay.env):
            replay.begin(ds.episode_ids()[0])
            for rgb, row in views(replay, scene, args.objects):
                frame = encode_frame(np.ascontiguousarray(rgb[..., ::-1]))
                name = f"{scene}-{row['focus']}-{row['instance']}.jpg"
                with (args.output / name).open('xb') as stream:
                    stream.write(frame)
                index.append(dict(row, file=name, sha256=hashlib.sha256(frame).hexdigest()))
        print(scene, len(index), flush=True)
    save(args.output / 'index.json', index)
    print(Counter((t, role) for t, role, _ in queries(index)))


if __name__ == '__main__':
    main()


