"""What a frontier partition does to the frontier, as numbers: the measures ``frontier_partition_survey`` takes.

Kept apart from the walk over recordings as ``frontier_view_metrics`` is
kept apart from ``frontier_view_replay``. Every measure is taken on the
units a rule would ask about: its clusters that survive the inventory (a
standing cell the planner reaches and sees its own boundary from), and for
the baseline the NODES its clusters are merged into (:func:`questions`).

**On the map of a decision** (:func:`tally_decision`; :func:`summarise_maps`
turns a tally, of one recording or pooled, into the numbers):

* ``questions`` -- how many the map holds, and how many per hundred
  frontier cells asked about;
* ``asked about`` -- the share of the reachable frontier cells in one of
  them, and where the rest went: ``left out by the rule`` (its noise
  floor); grouped by the rule and dropped by the inventory, either
  ``unreached`` (no member of the group is on the planner's graph: nothing
  a rule could do) or ``stranded`` (a member is, and the group was lost
  with the one cell that was to stand for it: what a rule pays for a
  cluster too spread out to stand on); and, for the baseline, ``under the
  node floor``;
* ``reach`` -- how far a frontier cell lies from the standing cell that
  stands for it. A cluster is given ONE goal; boundary far from it is
  boundary the visit may not look at (``far``: beyond a metre and a half,
  half a view);
* ``span`` -- how wide a cluster is: the box the model is shown round it
  (``over a view``: wider than the camera frames from two metres, 3 m;
  ``over a visit``: wider than the depth camera's range, 5 m);
* ``facing`` -- whether a cluster looks one way: the length of the mean of
  its cells' facings with the angle doubled, so the two flanks of a sliver
  (opposite ways along one axis) agree and the two walls of a corner do
  not. 1 is one axis, 0 is every way;
* ``redundant`` -- the share of clusters that look into unknown another
  cluster looks into: more than half of the unknown along its cells'
  facing, as far as a visit reaches, lies along another cluster's too. The
  second flank of a shadow is; a neighbour further along a wall, looking
  the same way, is not. An order that treats its nodes as independent
  counts such a space twice. (The rays are the ones ``body_visit`` joins
  by: this counts what that rule was written to remove, and is no
  independent evidence for it);
* ``kernel`` -- what the rule itself costs per decision.

**Along the route** (:func:`summarise_route`, over replays through the
method's own anchored registry, view selector and score-once ledger): node
ids and model calls per hundred actions, the share of nodes scored and of
node-actions with a score in hand, calls spent on a node gone two actions
later, and calls that showed the model a box it had already been shown in
the same picture (:func:`repeated_questions`).

Python 3.9 syntax, numpy and scipy.
"""
from __future__ import annotations

import time
from typing import Dict, List, Sequence

import numpy as np
from scipy.ndimage import label

from sparx_agency.core.planning.exploration.frontier_partitions import partition_cells
from sparx_agency.core.planning.exploration.frontier_partitions.facing import face_normals
from sparx_agency.core.planning.exploration.frontier_partitions.scales import SMOOTH_M, VIEW_M, VISIT_M
from sparx_agency.core.planning.exploration.room_costs import frontier_mask
from sparx_agency.core.planning.object_search.frontier_views.nodes import NodeSettings, frontier_nodes
from sparx_agency.tasks.planning.objnav_benchmark_runtime import frontier_view_metrics as metrics
from sparx_agency.tasks.planning.objnav_benchmark_runtime import frontier_view_replay as replay_tool

#: How far into the unknown a cluster is taken to look, along each of its cells' facing: as far as a visit
#: reaches, which is how far ``body_visit`` joins one stretch of boundary to another (``across.facing_pairs``).
LOOK_M = VISIT_M
#: A cluster is redundant when more than this share of the unknown it looks into another cluster looks into too.
REDUNDANT_SHARE = 0.5
#: A frontier cell farther than this from its cluster's standing cell is outside half a view of it.
FAR_M = 0.5 * VIEW_M
#: Two boxes in one picture are one question when they overlap by this much of their union.
REPEAT_IOU = 0.5
#: Lengths are tallied in bins of this width, so recordings pool without keeping every value.
BIN_M = 0.25
EDGES_M = np.arange(0.0, 12.0 + 0.5 * BIN_M, BIN_M)
SELECTED = replay_tool.SELECTED


def reachable_frontier(inputs: replay_tool.PlanningInputs, pose):
    """``(frontier, free, unknown)`` a partition is handed at ``pose``, or None where the agent stands on no floor.

    The population ``accessible_frontiers`` builds its inventory from: the
    frontier of the overlay inside the free component the agent is in.
    """
    world = inputs.world
    components, _ = label(world.grid == world.values.free, structure=np.ones((3, 3)))
    gx, gy = world.world_to_grid(pose.x, pose.y)
    if not world.in_bounds(gx, gy) or components[gy, gx] == 0:
        return None
    return frontier_mask(inputs.overlay, components == components[gy, gx])


def questions(world, inventory, partition: str) -> List:
    """The units a decision would ask about under ``partition``: ``(rows, cols, standing cell)`` each.

    The baseline's unit is not its cluster but its NODE -- the clusters
    merged within ``NodeSettings.merge_m`` of the longest and kept from
    ``min_cells`` up, standing at the longest one's goal -- so it is
    measured on nodes, built by the method's own ``frontier_nodes``. Every
    other rule's clusters reach the registry unmerged and are its nodes.
    Identity over time (retired faces, anchors) is the route replay's.
    """
    if partition == "baseline":
        nodes = frontier_nodes(world, inventory.clusters, NodeSettings().registry(), 0)
        return [(node.rows, node.cols, node.cell) for node in nodes]
    return [(cluster.rows, cluster.cols, cluster.cell) for cluster in inventory.clusters]


def looked_into(unknown, rows, cols, facing, depth: int) -> np.ndarray:
    """The unknown cells a group of frontier cells looks into, as flat indices: along each cell's facing, to the first known cell.

    One ray a cell and no spread: two stretches of one straight wall look
    past each other and share nothing, where growing the unknown behind
    each a metre every way would overlap them at every cut.
    """
    height, width = unknown.shape
    steps = np.arange(1, depth + 1, dtype=np.float64)
    x = np.rint(cols[:, None] + facing[:, 0:1] * steps[None, :]).astype(np.int64)
    y = np.rint(rows[:, None] + facing[:, 1:2] * steps[None, :]).astype(np.int64)
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    dark = np.zeros(x.shape, dtype=bool)
    dark[inside] = unknown[y[inside], x[inside]]
    reached = np.logical_and.accumulate(dark, axis=1)
    return np.unique(y[reached] * width + x[reached])


def new_tally() -> Dict:
    """An empty record of what one partition did on the decisions surveyed; every field adds across recordings."""
    return {"decisions": 0, "frontier_cells": 0, "grouped_cells": 0, "unreached_cells": 0, "stranded_cells": 0,
            "assigned_cells": 0, "clusters": 0, "far_cells": 0, "over_view": 0, "over_visit": 0,
            "reach_bins": [0] * (len(EDGES_M) - 1), "span_bins": [0] * (len(EDGES_M) - 1),
            "facing_sum": 0.0, "facing_cells": 0, "redundant_clusters": 0, "kernel_ms": []}


def add_tallies(total: Dict, tally: Dict) -> Dict:
    """``total`` with ``tally`` added: counts summed, bins summed bin by bin, timings joined."""
    return {key: ([a + b for a, b in zip(total[key], value)] if key.endswith("_bins") else total[key] + value)
            for key, value in tally.items()}


def _bins(values_m) -> List[int]:
    return np.histogram(np.minimum(np.asarray(values_m, dtype=float), EDGES_M[-1] - 1e-9), bins=EDGES_M)[0].tolist()


def tally_decision(tally: Dict, name: str, inputs: replay_tool.PlanningInputs, pose, masks) -> None:
    """Add one decision under partition ``name`` to ``tally``.

    Args:
        tally: The record to add to (:func:`new_tally`).
        name: The partition.
        inputs: The map and cost grids of the decision.
        pose: Where the agent stands.
        masks: ``(frontier, free, unknown)`` from :func:`reachable_frontier`.
    """
    frontier, free, unknown = masks
    world = inputs.world
    resolution = float(world.resolution)
    started = time.perf_counter()
    groups = list(partition_cells(name, frontier, free, unknown, resolution))
    tally["kernel_ms"].append(round(1000.0 * (time.perf_counter() - started), 3))
    inventory = replay_tool.inventory_of(inputs, pose, partition=name)
    asked = questions(world, inventory, name)
    tally["decisions"] += 1
    tally["frontier_cells"] += int(frontier.sum())
    tally["clusters"] += len(asked)
    # Where the frontier that is not asked about went: left out by the rule, or grouped by it and dropped by the
    # inventory -- with no member the planner reaches, or stranded: reachable, and lost with the one cell that
    # was to stand for the group.
    reached = np.isfinite(inventory.distance_m)
    for rows, cols in groups:
        tally["grouped_cells"] += int(rows.size)
        if not inventory.cells[rows, cols].any():
            tally["stranded_cells" if reached[rows, cols].any() else "unreached_cells"] += int(rows.size)
    _tally_shapes(tally, asked, unknown, resolution)


def _tally_shapes(tally: Dict, asked: Sequence, unknown, resolution: float) -> None:
    """What the questions of one decision are like: reach, span, facing and what each looks into."""
    reach, span, regions = [], [], []
    depth = max(1, int(round(LOOK_M / resolution)))
    for rows, cols, cell in asked:
        tally["assigned_cells"] += int(rows.size)
        reach.append(np.hypot(cols - cell[0], rows - cell[1]) * resolution)
        span.append(2.0 * resolution * float(np.hypot(cols - cols.mean(), rows - rows.mean()).max()))
        normals = face_normals(unknown, rows, cols, SMOOTH_M / resolution)
        decided = np.hypot(normals[:, 0], normals[:, 1]) > 0.0
        if decided.any():
            doubled = 2.0 * np.arctan2(normals[decided, 1], normals[decided, 0])
            tally["facing_sum"] += float(np.hypot(np.cos(doubled).mean(), np.sin(doubled).mean())) * int(decided.sum())
            tally["facing_cells"] += int(decided.sum())
        regions.append(looked_into(unknown, rows, cols, normals, depth))
    if not asked:
        return
    reach = np.concatenate(reach)
    tally["far_cells"] += int((reach > FAR_M).sum())
    tally["over_view"] += sum(1 for value in span if value > VIEW_M + resolution)
    tally["over_visit"] += sum(1 for value in span if value > VISIT_M + resolution)
    for key, values in (("reach_bins", reach), ("span_bins", span)):
        tally[key] = [a + b for a, b in zip(tally[key], _bins(values))]
    # A cluster is redundant when most of the unknown it looks into another cluster looks into too.
    lookers = np.bincount(np.concatenate(regions), minlength=unknown.size)
    tally["redundant_clusters"] += sum(
        1 for region in regions if region.size and float((lookers[region] >= 2).mean()) > REDUNDANT_SHARE)


def summarise_maps(tally: Dict) -> Dict:
    """The numbers of one partition's tally (of one recording, or pooled)."""
    def share(part, whole):
        return round(part / whole, 4) if whole else None

    def quantile(bins, q):
        total = sum(bins)
        if not total:
            return None
        return round(float(EDGES_M[1:][int(np.searchsorted(np.cumsum(bins), q * total))]), 2)

    kernel, cells = tally["kernel_ms"], tally["frontier_cells"]
    kept = tally["grouped_cells"] - tally["unreached_cells"] - tally["stranded_cells"]
    return {"decisions": tally["decisions"],
            "clusters_per_decision": round(tally["clusters"] / tally["decisions"], 2) if tally["decisions"] else None,
            "per_100_cells": round(100.0 * tally["clusters"] / tally["assigned_cells"], 2) if tally["assigned_cells"] else None,
            "assigned": share(tally["assigned_cells"], cells),
            "left_out": share(cells - tally["grouped_cells"], cells),
            "unreached": share(tally["unreached_cells"], cells),
            "stranded": share(tally["stranded_cells"], cells),
            # Grouped, kept by the inventory, and under the floor of the unit asked about: the baseline's nodes.
            # Nothing for a rule whose clusters are its nodes.
            "under_node_floor": share(kept - tally["assigned_cells"], cells),
            "reach_p50_m": quantile(tally["reach_bins"], 0.5), "reach_p90_m": quantile(tally["reach_bins"], 0.9),
            "far": share(tally["far_cells"], tally["assigned_cells"]),
            "span_p50_m": quantile(tally["span_bins"], 0.5), "span_p90_m": quantile(tally["span_bins"], 0.9),
            "over_view": share(tally["over_view"], tally["clusters"]),
            "over_visit": share(tally["over_visit"], tally["clusters"]),
            "facing": share(tally["facing_sum"], tally["facing_cells"]),
            "redundant": share(tally["redundant_clusters"], tally["clusters"]),
            "kernel_ms_p50": round(float(np.median(kernel)), 2) if kernel else None,
            "kernel_ms_p95": round(float(np.percentile(kernel, 95)), 2) if kernel else None}


def _overlap(first, second) -> float:
    """Intersection over union of two ``(u_min, v_min, u_max, v_max)`` boxes, a pixel added so a line has an area."""
    width = min(first[2], second[2]) - max(first[0], second[0]) + 1.0
    height = min(first[3], second[3]) - max(first[1], second[1]) + 1.0
    if width <= 0.0 or height <= 0.0:
        return 0.0
    first_area = (first[2] - first[0] + 1.0) * (first[3] - first[1] + 1.0)
    second_area = (second[2] - second[0] + 1.0) * (second[3] - second[1] + 1.0)
    return width * height / (first_area + second_area - width * height)


def repeated_questions(events) -> int:
    """How many scorings showed the model, in their first picture, a box an earlier scoring had shown it there."""
    shown: Dict[str, list] = {}
    repeats = 0
    for event in sorted(events, key=lambda e: (e.step, e.node.node_id)):
        view = event.views.views[0]
        boxes = shown.setdefault(view.name, [])
        repeats += any(_overlap(view.window, box) >= REPEAT_IOU for box in boxes)
        boxes.append(view.window)
    return repeats


def summarise_route(results: Sequence[Dict]) -> Dict:
    """The numbers of one partition's replays, pooled over recordings.

    ``results`` are ``frontier_view_metrics.summarise`` records, each with
    the ``repeats`` of its replay added.
    """
    pooled = metrics.pooled(results) if len(results) > 1 else results[0]
    selected = pooled["variants"][SELECTED]
    steps, calls = pooled["steps"], selected["calls"]
    repeats = sum(result["repeats"] for result in results)
    return {"episodes": len(results), "actions": steps, "ids": pooled["nodes"]["ids"],
            "ids_per_100_actions": round(100.0 * pooled["nodes"]["ids"] / max(1, steps), 2),
            "nodes_per_action": pooled["nodes"]["per_action_mean"], "calls": calls,
            "calls_per_100_actions": selected["calls_per_100_steps"], "scored_share": selected["scored_share"],
            "score_in_hand": selected["node_actions_with_a_score"],
            "gone_soon": round(selected["calls_on_nodes_gone_soon"] / calls, 4) if calls else None,
            "repeats": round(repeats / calls, 4) if calls else None,
            "never_scored_long_lived": selected["never_scored_long_lived"],
            "median_seen": selected["median_seen_fraction"], "median_window_px": selected["median_window_px"],
            "inventory_as_recorded": "%d of %d" % (pooled["inventory"]["as_recorded"], pooled["inventory"]["compared"]),
            "discovery_grids": sorted({result.get("discovery_grid", "") for result in results})}

