"""Recorder-only geometry of the actual live anchored nodes; never re-cluster a recorded map to infer an ID."""
import numpy as np


def frontier_cluster_geometry(policy):
    """Return exact current member cells and constituent boundaries, aligned to the step's search snapshot."""
    search = policy.frontiers
    if not search.anchored:
        raise ValueError('frontier cluster diagnostics require anchored RPT')
    world, floor = policy.last_world, policy.mapping.floor_id
    if world is None:
        raise ValueError('no live occupancy map for the frontier diagnostic')
    h, w = world.grid.shape
    members = []
    for i, node in sorted(search.nodes.items()):
        track = search.registry.by_id[i]
        if (node.floor_id != floor or track.retired >= 0 or len(node.part_sizes) != node.parts
                or len(node.goal_cells) != node.parts or sum(node.part_sizes) != node.size_cells):
            raise ValueError('inconsistent live frontier geometry for ID %d' % i)
        cells = np.ravel_multi_index((node.rows, node.cols), (h, w))
        members.append(dict(id=int(i), birth_step=int(track.born), cell_count=node.size_cells,
                            cells=cells.tolist(), part_sizes=list(node.part_sizes),
                            part_goals=[list(map(int, c)) for c in node.goal_cells]))
    return dict(schema='live-frontier-cells/1', floor_id=int(floor), shape=[h, w],
                origin=[world.origin_x, world.origin_y], resolution_m=world.resolution, nodes=members)
