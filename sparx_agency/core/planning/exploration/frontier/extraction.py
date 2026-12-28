"""Partition observed free/unknown boundaries and choose passable representatives."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from sparx_agency.core.planning.environment import OccupancyGrid2D

from ..frontier_partitions import partition_cells
from .cluster import FrontierCluster


def snap_cell(ids: np.ndarray, gx: int, gy: int,
              max_radius: int) -> Optional[Tuple[int, int]]:
    """The nearest ON-GRAPH cell to ``(gx, gy)``, or None within the radius.

    Returns the cell itself when it is already on the graph. Otherwise
    searches expanding square windows and returns the EUCLIDEAN-nearest
    passable cell in the first window that contains one -- nearest by true
    distance rather than by ring order, so a diagonal neighbour never beats
    an orthogonal one that is genuinely closer.

    Args:
        ids: The ``(H, W)`` index image from :func:`passable_graph`.
        gx: Cell column.
        gy: Cell row.
        max_radius: Largest window half-width to try, in cells.

    Returns:
        ``(gx, gy)`` of a passable cell, or None.
    """
    h, w = ids.shape
    if 0 <= gx < w and 0 <= gy < h and ids[gy, gx] >= 0:
        return int(gx), int(gy)
    for r in range(1, int(max_radius) + 1):
        y0, y1 = max(0, gy - r), min(h, gy + r + 1)
        x0, x1 = max(0, gx - r), min(w, gx + r + 1)
        if y0 >= y1 or x0 >= x1:
            continue
        window = ids[y0:y1, x0:x1]
        ys, xs = np.nonzero(window >= 0)
        if ys.size == 0:
            continue
        cy = ys + y0
        cx = xs + x0
        d2 = (cx - gx) ** 2 + (cy - gy) ** 2
        k = int(np.argmin(d2))
        return int(cx[k]), int(cy[k])
    return None


def frontier_clusters(world: OccupancyGrid2D,
                      room_mask: np.ndarray,
                      ids: np.ndarray,
                      min_cluster_cells: int = 4,
                      snap_radius_cells: int = 8,
                      split_sides: bool = True, *, partition: str = 'baseline'
                      ) -> List[FrontierCluster]:
    """Every unscanned boundary inside ``room_mask``, cells and all -- one per SIDE of a block of unknown.

    A frontier cell is a free cell 4-adjacent to an unknown one -- the same
    definition ``room_stats.count_frontier_clusters`` uses, so the goals built
    on this and the ``frontier_clusters`` the scene graph reports are the same
    population. Each cluster is stood for by its MEMBER cell nearest the
    centroid, snapped onto the passable graph so the planner will accept it;
    a cluster with no passable cell within ``snap_radius_cells`` is dropped,
    not proposed.

    The member cell, not the centroid itself: a frontier is usually an arc
    -- the edge of the depth range, bowed around the robot -- and the
    centroid of an arc lies inside the space already seen. A goal there has
    no unknown cell near it on the action it is adopted, so a sweep that
    keeps a goal only while unknown space remains around it retired every
    goal at once, and the next arc's centroid landed within the "recently
    retired" radius of the last one, so the room read exhausted with three
    clusters showing. On the boundary a goal is informative by construction.

    **Split by side (since 2026-10-22).** A component that wraps round a
    block of unknown -- the floor seen along two or three sides of an
    unmapped room -- is cut at the block's corners into one cluster per
    side (:mod:`~sparx_agency.core.mapping.topology.frontier_split`), so
    every way in has a goal and a marker; an arc bulging into the unknown
    stays one cluster. ``split_sides=False`` is the historical
    one-component-one-goal.

    The one place the frontier is extracted for goal-making:
    :func:`frontier_cluster_cells` and :func:`in_room_frontier_goals` order
    these by size,
    :func:`~sparx_agency.core.planning.exploration.frontier_ranking.ranked_frontier_goals`
    by utility, and
    :func:`~sparx_agency.core.planning.exploration.frontier_ranking.frontier_goals_by_room`
    assigns them to rooms. Two extractions would drift.

    Args:
        world: The BEV grid.
        room_mask: ``(H, W)`` bool, True inside the room; all-True for the
            whole floor.
        ids: The index image from :func:`passable_graph`.
        min_cluster_cells: Clusters smaller than this are noise and dropped.
        snap_radius_cells: How far the goal cell may move to reach the
            passable graph.
        split_sides: Cut a component at the corners of the unknown it wraps
            (the default).
        partition: Membership rule. Paper kernels have their own size and
            splitting criteria; ``min_cluster_cells`` and ``split_sides`` are baseline-only.

    Returns:
        One :class:`FrontierCluster` per surviving cluster, in label order
        (a split component's parts follow each other).
    """
    frontier, free, unknown = frontier_mask(world, room_mask)
    out: List[FrontierCluster] = []
    for ys, xs in partition_cells(partition, frontier, free, unknown, world.resolution,
                                  min_cluster_cells=min_cluster_cells, split_sides=split_sides):
        nearest = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))
        cell = snap_cell(ids, int(xs[nearest]), int(ys[nearest]), int(snap_radius_cells))
        if cell is None:
            continue
        out.append(FrontierCluster(size=int(ys.size), cell=(int(cell[0]), int(cell[1])), rows=ys, cols=xs))
    return out


def frontier_mask(world: OccupancyGrid2D, room_mask: np.ndarray
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The frontier every partition is handed: free cells 4-adjacent to an unknown one, inside ``room_mask``.

    The one definition :func:`frontier_clusters` groups and
    ``objnav_benchmark_runtime/frontier_partition_survey`` measures against,
    so what a partition left out is counted on the population it was given.

    Args:
        world: The BEV grid.
        room_mask: ``(H, W)`` bool, True where a frontier cell may lie.

    Returns:
        ``(frontier, free, unknown)``, each ``(H, W)`` bool.
    """
    grid = world.grid
    free = grid == world.values.free
    unknown = grid == world.values.unknown
    adj = np.zeros_like(unknown)
    adj[:-1, :] |= unknown[1:, :]
    adj[1:, :] |= unknown[:-1, :]
    adj[:, :-1] |= unknown[:, 1:]
    adj[:, 1:] |= unknown[:, :-1]
    return free & adj & np.asarray(room_mask, dtype=bool), free, unknown


def frontier_cluster_cells(world: OccupancyGrid2D,
                           room_mask: np.ndarray,
                           ids: np.ndarray,
                           min_cluster_cells: int = 4,
                           snap_radius_cells: int = 8
                           ) -> List[Tuple[int, Tuple[int, int]]]:
    """Every unscanned boundary inside one room, as ``(size, snapped cell)``.

    A thin view over :func:`frontier_clusters` for callers that only want a
    goal per cluster; see there for the definition and the snapping rule.

    Args:
        world: The BEV grid.
        room_mask: ``(H, W)`` bool, True inside the room.
        ids: The index image from :func:`passable_graph`.
        min_cluster_cells: Clusters smaller than this are noise and dropped.
        snap_radius_cells: How far a cluster centroid may move to reach the
            passable graph.

    Returns:
        ``(size_cells, (gx, gy))`` per surviving cluster, in label order.
    """
    return [(c.size, c.cell) for c in frontier_clusters(
        world, room_mask, ids, min_cluster_cells, snap_radius_cells)]
