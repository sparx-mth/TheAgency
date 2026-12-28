"""Recover first-view quality omitted by the pristine legacy baseline. Geometry only, never infer an answer."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from sparx_agency.core.planning.exploration.frontier import NodeSettings, frontier_nodes
from sparx_agency.core.planning.object_search.frontier_views.settings import ViewSettings
from sparx_agency.core.planning.object_search.frontier_search.settings import LifecycleSettings
from sparx_agency.core.planning.object_search.frontier_views.sight import SightScene
from sparx_agency.core.planning.object_search.settings import RPTSettings
from sparx_agency.core.planning.planners.astar.weighted_planner_2d import WeightedAStarPlanner2D
from sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_view_frames import pose_of
from sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_view_replay import inventory_at
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import protocol_for
from sparx_agency.tasks.planning.objnav_benchmark_runtime.review_recording import MapAtStep


def measure(recording, adaptation, camera):
    settings, views, weak = NodeSettings(), ViewSettings(), LifecycleSettings()
    planner = WeightedAStarPlanner2D(RPTSettings(**adaptation).planner_params())
    maps = MapAtStep(recording)
    if not maps.exact:
        raise ValueError('baseline view quality requires an exact step journal')
    counts, poses, measured = Counter(), {}, set()
    with (recording/'steps.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            step, pose = row['step'], pose_of(row)
            poses[step] = pose
            search = row['method']['search']
            events = []
            for n in search['frontier_nodes']:
                key = n['id'], tuple(n['frames'])
                if key[1] and key not in measured:
                    events.append(n)
                    measured.add(key)
            if not events:
                continue
            floor = row['method']['floor_id']
            world, settled, inv = inventory_at(maps, planner, step, floor, pose)
            geometry = frontier_nodes(world, inv.clusters, settings.registry(), floor, settings)
            for n in events:
                counts['submitted'] += 1
                same = [g for g in geometry if np.allclose(n['xy'], g.xy, atol=1e-5, rtol=0)]
                if len(same) != 1 or search['frontier_inventory_step'] != step:
                    counts['unmatched'] += 1
                    continue
                node, = same
                scene = SightScene(world, node.rows, node.cols, camera, views, settled)
                sights = [scene.sight(poses[int(Path(name).stem.split('_')[-1])]) for name in n['frames']]
                quality = np.maximum.reduce([s.quality for s in sights]).mean()
                through = np.logical_or.reduce([s.through & (s.quality > 0) for s in sights]).mean()
                counts['weak'] += int(quality < weak.weak_score or through < weak.weak_through)
    return dict(counts)


def main(root):
    ids = json.loads((root/'ids.json').read_text())
    result = {}
    for i in ids:
        folder = root/'baseline'/i.split('/')[0]
        cfg = json.loads((folder/'run.json').read_text())['config']
        rec = folder/'recordings'/hashlib.sha256(i.encode()).hexdigest()[:12]
        if not (rec/'metrics.json').exists():
            raise ValueError('incomplete baseline recording: ' + i)
        result[i] = measure(rec, cfg['method']['adaptation'], protocol_for('v1').camera())
    (root/'baseline_view_quality.json').write_text(json.dumps(result, indent=2))
    print(dict(sum((Counter(v) for v in result.values()), Counter())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
