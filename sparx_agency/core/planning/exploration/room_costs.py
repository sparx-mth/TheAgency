"""Arc weights between room centres, and the HPP-PT instance RPT* consumes.

Two failures this exists to prevent, both measured on the committed hospital
BEV fixture (413x200 @ 0.15 m, 29 watershed rooms):

* **A room centre that is not a place.** A room's centroid is the arithmetic
  mean of its mask cells, so on an L-shaped room it lands inside the room's own
  wall, and inside the planner's 0.4 m inflation skirt it is unreachable even
  when the floor beneath it is free. FIVE of the fixture's 29 centroids read as
  blocked. A search that plans to them silently never visits those rooms and
  reports nothing at all. :func:`room_nodes` snaps every centre onto a cell the
  planner will actually accept, and DROPS a room that has none rather than
  handing the solver a fabricated arc weight.
* **N^2 A\\* is too slow to run in a tick.** 29 rooms is 406 unordered pairs,
  and pairwise :class:`WeightedAStarPlanner2D` costs 6.6 s -- six ticks of a
  1 Hz replan loop, on the single-threaded ROS executor. One multi-source
  Dijkstra sweep over the same passable set answers all 841 entries in 111 ms
  (4 ms cost field + 6 ms graph build + 102 ms for 29 sources), leaving 89% of
  the tick free.

**The weight is BINARY, never the planner's shaped cost, and this is a
correctness requirement rather than a preference.** RPT*'s dominance pruning
consumes the triangle inequality directly, so a non-metric cost matrix makes
the solver discard optimal orders with no error anywhere. Sweeping the shaped
clearance cost is 1.6x inflated, is not in metres, and is not metric. Sweeping
unit step weights over the same passable cells gives a matrix whose worst
triangle-inequality violation over all 24389 triples of the fixture is exactly
0.000000000 m, and which is symmetric by construction because the graph is
built with forward neighbours only and traversed undirected.

The cost field is passed IN rather than rebuilt here, so the matrix and the
transit leg the aircraft actually flies share one passable set. They still
disagree by a few percent on any individual leg -- the flown A* centres itself
in corridors and chamfers the grid staircase, this sweep does neither -- so
treat an arc weight as a good estimate of the leg, not a promise about it.

numpy and scipy, no ROS. Deliberately NOT re-exported from this package's
``__init__.py``: the facade is imported inside the Noetic FALCON container,
which has neither.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import (Any, Dict, List, Mapping, Optional, Sequence, Tuple)

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import csgraph_from_dense, dijkstra, floyd_warshall

from sparx_agency.core.planning.environment import OccupancyGrid2D
from sparx_agency.core.planning.exploration.frontier_partitions import partition_cells

SQRT2 = float(np.sqrt(2.0))
"""Diagonal step, in cells. The graph is 8-connected."""

P_CLAMP_DEFAULT = 1.0 - 1e-6
"""RPT*'s heuristic divides by ``1 - p(v)``, so p must stay strictly below 1."""


@dataclass(frozen=True)
class RoomNode:
    """One room reduced to a single place the aircraft can be sent.

    Attributes:
        pid: The scene-graph persistent room id this node stands for.
        cell: ``(gx, gy)`` of a cell the planner accepts -- finite cost, so
            outside every wall and every inflation skirt.
        xy: That cell's CENTRE in world ENU metres. Not the raw centroid:
            when ``snapped`` is set they are different places, and this is
            the one that can be flown to.
        snapped: True when the room's raw centroid was not passable and this
            node is the nearest cell that is. Worth surfacing to an operator
            wondering why a goal sits off-centre in its room.
    """

    pid: int
    cell: Tuple[int, int]
    xy: Tuple[float, float]
    snapped: bool


@dataclass(frozen=True)
class HppPtInstance:
    """The Hamiltonian-Path-with-Probabilistic-Terminals instance for RPT*.

    Every array is over the SAME index space, ``0 .. N-1``, and
    :attr:`index_to_pid` is the only bridge back to scene-graph pids. A
    solver may treat this as opaque numeric data.

    Attributes:
        C: ``float64 [N, N]`` arc weights, ``C[i, j]`` = cost of going from
            i to j. Symmetric, metric, and finite everywhere -- rooms that
            could not reach the depot are removed before this is built, not
            left as infinities, because RPT* requires a complete graph.
        p: ``float64 [N]`` probability the target is at each vertex, each
            strictly inside ``[0, 1)``. NOT normalised to sum to 1 by
            default: normalising over only the rooms mapped so far asserts
            the target is certainly in one of them, which structurally
            suppresses flying toward unmapped space.
        depot: Index of the vertex the tour starts from -- the room the
            aircraft is in or nearest to, or an appended vertex at its
            actual pose. Free to be any index; nothing assumes 0.
        index_to_pid: ``index -> pid``. The depot's entry is its room's pid,
            or ``-1`` when the depot is the aircraft's own pose.
        nodes: The :class:`RoomNode` behind each index, same order.
        units: ``'metres'`` or ``'seconds'``. Seconds once a cruise speed
            and a per-room search budget have been folded in.
        build_ms: Wall time this instance took to assemble, so a node can
            watch the cost of the sweep grow as the map fills.
    """

    C: np.ndarray
    p: np.ndarray
    depot: int
    index_to_pid: Tuple[int, ...]
    nodes: Tuple[RoomNode, ...]
    units: str
    build_ms: float

    @property
    def n(self) -> int:
        """Number of vertices."""
        return int(self.C.shape[0])


# -- the passable graph ---------------------------------------------------
def passable_graph(cost: np.ndarray) -> Tuple[np.ndarray, Any]:
    """Compact the planner's passable cells into a unit-weight 8-graph.

    Args:
        cost: ``(H, W)`` float cost array from
            :meth:`WeightedAStarPlanner2D.cost_for`, ``inf`` where blocked.

    Returns:
        ``(ids, graph)`` where ``ids`` is ``int64 (H, W)`` carrying each
        passable cell's node index and ``-1`` off-graph, and ``graph`` is a
        CSR matrix over ``ids.max() + 1`` nodes holding only FORWARD edges.
        Traverse it with ``directed=False``: that supplies the reverse arcs
        and is what makes the resulting matrix symmetric by construction.

    Only the passable cells become nodes (58053 of the fixture's 82600),
    which is what keeps the build at ~6 ms rather than ~9 ms.
    """
    passable = np.isfinite(cost)
    h, w = cost.shape
    ids = np.full((h, w), -1, dtype=np.int64)
    n = int(passable.sum())
    if n == 0:
        return ids, coo_matrix((0, 0), dtype=np.float64).tocsr()
    ids[passable] = np.arange(n, dtype=np.int64)

    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    wts: List[np.ndarray] = []
    # Forward neighbours only. (0,-1) and (-1,*) are the same edges reversed.
    for dy, dx, step in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, SQRT2), (1, -1, SQRT2)):
        ay0, ay1 = max(0, -dy), h - max(0, dy)
        ax0, ax1 = max(0, -dx), w - max(0, dx)
        by0, by1 = max(0, dy), h + min(0, dy) if dy else h
        bx0, bx1 = max(0, dx), w + min(0, dx) if dx else w
        a_ids = ids[ay0:ay1, ax0:ax1]
        b_ids = ids[by0:by1, bx0:bx1]
        both = (a_ids >= 0) & (b_ids >= 0)
        if not both.any():
            continue
        rows.append(a_ids[both])
        cols.append(b_ids[both])
        wts.append(np.full(int(both.sum()), step, dtype=np.float64))

    if not rows:
        return ids, coo_matrix((n, n), dtype=np.float64).tocsr()
    graph = coo_matrix(
        (np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n), dtype=np.float64).tocsr()
    return ids, graph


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


def room_nodes(world: OccupancyGrid2D,
               cost: np.ndarray,
               centroids: Mapping[int, Tuple[float, float]],
               snap_radius_m: float = 2.0,
               ids: Optional[np.ndarray] = None
               ) -> Tuple[List[RoomNode], List[int]]:
    """Turn ``{pid: centroid_xy}`` into flyable nodes, dropping the unflyable.

    Args:
        world: The grid the centroids are expressed against.
        cost: The planner's cost array for ``world``.
        centroids: ``{pid: (x, y)}`` in world ENU metres.
        snap_radius_m: How far a blocked centroid may be moved.
        ids: The index image from :func:`passable_graph`, when the caller
            already has one. Recomputed if omitted.

    Returns:
        ``(nodes, dropped_pids)``, nodes in ascending pid order so the index
        space is deterministic across ticks for an unchanged room set.
    """
    if ids is None:
        ids, _ = passable_graph(cost)
    radius = max(1, int(round(float(snap_radius_m) / world.resolution)))
    nodes: List[RoomNode] = []
    dropped: List[int] = []
    for pid in sorted(int(p) for p in centroids):
        wx, wy = centroids[pid]
        gx, gy = world.world_to_grid(float(wx), float(wy))
        cell = snap_cell(ids, gx, gy, radius)
        if cell is None:
            dropped.append(int(pid))
            continue
        snapped = (cell[0], cell[1]) != (gx, gy)
        x, y = world.grid_to_world(cell[0], cell[1])
        nodes.append(RoomNode(pid=int(pid), cell=(int(cell[0]), int(cell[1])),
                              xy=(float(x), float(y)), snapped=bool(snapped)))
    return nodes, dropped


def cost_matrix(world: OccupancyGrid2D,
                graph: Any,
                ids: np.ndarray,
                cells: Sequence[Tuple[int, int]]) -> np.ndarray:
    """All-pairs shortest path length in METRES between the given cells.

    One multi-source Dijkstra sweep, then the columns at the sources. Entries
    for a pair with no path through free space are ``inf``.

    Args:
        world: The grid, for its resolution.
        graph: The CSR graph from :func:`passable_graph`.
        ids: The matching index image.
        cells: ``(gx, gy)`` per vertex, every one already on the graph.

    Returns:
        ``float64 [N, N]``, symmetric, zero on the diagonal.
    """
    n = len(cells)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    src = np.array([ids[gy, gx] for gx, gy in cells], dtype=np.int64)
    dist = dijkstra(graph, directed=False, indices=src)
    out = np.asarray(dist[:, src], dtype=np.float64) * float(world.resolution)
    # The sweep is exact and undirected, so any asymmetry here is float noise
    # from the two orderings; averaging keeps the matrix exactly symmetric,
    # which RPT* checks for.
    out = 0.5 * (out + out.T)
    np.fill_diagonal(out, 0.0)
    return out


def prefer_cost_matrix(world: OccupancyGrid2D,
                       full: np.ndarray,
                       preferred_cost: np.ndarray,
                       cells: Sequence[Tuple[int, int]]) -> np.ndarray:
    """``full`` with every pair measured at the preferred standoff where that graph connects them.

    Args:
        world: The grid, for its resolution.
        full: The all-pairs matrix at the body radius, ``[N, N]`` metres.
        preferred_cost: The cost array at the preferred standoff.
        cells: ``(gx, gy)`` per vertex, in ``full``'s order.

    Returns:
        A copy of ``full`` where ``full[i, j]`` is the preferred-standoff
        distance for every pair of vertices on the preferred graph with a
        finite path between them; other entries are unchanged.
    """
    if full.shape != (len(cells), len(cells)):
        raise ValueError("full %r does not match %d cells" % (full.shape, len(cells)))
    ids, graph = passable_graph(preferred_cost)
    on = [i for i, (gx, gy) in enumerate(cells) if ids[gy, gx] >= 0]
    if len(on) < 2:
        return full
    sub = cost_matrix(world, graph, ids, [cells[i] for i in on])
    out = np.array(full, dtype=np.float64, copy=True)
    index = np.array(on, dtype=np.int64)
    block = out[np.ix_(index, index)]
    finite = np.isfinite(sub)
    block[finite] = sub[finite]
    out[np.ix_(index, index)] = block
    return out


def build_instance(world: OccupancyGrid2D,
                   cost: np.ndarray,
                   centroids: Mapping[int, Tuple[float, float]],
                   probs: Mapping[int, float],
                   depot_xy: Optional[Tuple[float, float]] = None,
                   snap_radius_m: float = 2.0,
                   cruise_speed_mps: float = 0.30,
                   search_time_s: float = 0.0,
                   frontier_weight: float = 0.0,
                   frontier_counts: Optional[Mapping[int, int]] = None,
                   p_clamp: float = P_CLAMP_DEFAULT,
                   leaves: Optional[Mapping[int, float]] = None,
                   service_s: Optional[Mapping[int, float]] = None,
                   preferred_cost: Optional[np.ndarray] = None
                   ) -> Tuple[HppPtInstance, List[int]]:
    """Assemble the complete, finite, metric instance RPT* takes.

    Args:
        world: The BEV grid, wrapped with the BEV's own occupancy values.
        cost: ``WeightedAStarPlanner2D.cost_for(world)[0]`` -- passed in so
            the matrix and the flown transit share one passable set.
        centroids: ``{pid: (x, y)}`` room centres from the scene graph --
            or, for a node that stands for something beyond the map (a
            staircase), the passable point on THIS map it is reached
            through.
        probs: ``{pid: probability}`` from the LLM oracle. A pid absent here
            scores 0.0 rather than being dropped -- an unranked room is a
            room worth visiting last, not one that does not exist.
        depot_xy: The aircraft's pose. When given it becomes its OWN vertex,
            appended last with ``p = 0`` and pid ``-1``, so the first leg is
            costed from where the aircraft actually is rather than from the
            centre of whichever room it happens to be standing in. When
            omitted the depot is the room nearest the first centroid.
        snap_radius_m: How far a blocked centre may be moved.
        cruise_speed_mps: Divides metres into seconds. Ignored when it is
            not positive, which leaves ``units='metres'``.
        search_time_s: The per-room mapping budget, folded into every arc
            ENTERING a room. HPP-PT has no per-vertex service time, but our
            loop spends this at every vertex and in a hospital it dominates
            inter-room transit -- so optimising the paper's objective
            verbatim would optimise the wrong quantity. Folding it into
            entering arcs provably preserves the triangle inequality
            (``c(u,w) + T_w <= c(u,v) + T_v + c(v,w) + T_w`` for ``T_v >=
            0``) and makes the solver charge it under the correct
            not-found-yet discount.
        frontier_weight: Blend weight in ``[0, 1]`` mixing an unexplored-space
            term into p. 0 uses the oracle alone.
        frontier_counts: ``{pid: frontier_clusters}`` for that blend.
        p_clamp: Ceiling applied to every probability. Mandatory: RPT*'s
            heuristic divides by ``1 - p(v)``, and a scene graph with one
            room hands a sum-to-1 oracle vector straight to a division by
            zero.
        leaves: ``{pid: metres}`` -- a node that hangs off its map point by
            a corridor of this length, walked in AND out. A staircase is the
            case: its point on this map is the foot of the flight, and the
            node itself -- the other storey -- lies a flight plus the fixed
            cost of a storey change beyond it, so every arc into it AND
            every arc out of it back to this storey's rooms carries that
            length. Charging it on every incident arc is what makes RPT*
            see that going upstairs puts every room down here that much
            further away. A leaf is a graph edge, so the matrix stays
            metric: ``c'(u,w) = c(u,w) + l_u + l_w <= c(u,v) + l_u + l_v +
            c(v,w) + l_v + l_w = c'(u,v) + c'(v,w)``.
        service_s: ``{pid: seconds}`` -- a node whose visit costs a
            different time than ``search_time_s``: an opening the search
            only looks into from the threshold is a few actions, not a
            room's scan. Folded into the node's entering arcs exactly as
            ``search_time_s`` is, so the same triangle-inequality argument
            holds. Nodes absent here keep ``search_time_s``.
        preferred_cost: Optional cost array at the planner's PREFERRED
            standoff beside ``cost`` at the body radius. A* flies the
            preferred route wherever one exists and squeezes only when it
            must, so with this given every arc between two nodes both
            reachable at the preferred standoff is measured there; the
            body-radius distance stands only where the preferred graph
            does not connect them. These are direct leg estimates: mixing two
            graphs need not itself be metric. For ordering, use the shortest
            chain of those feasible legs through the retained vertices (depot
            included), before adding leaf or service costs. This does not
            change reachability, the commanded goal, or A*'s clearance rule.

    Returns:
        ``(instance, dropped_pids)``. Dropped covers both rooms with no
        passable cell within ``snap_radius_m`` and rooms with no path from
        the depot -- RPT* requires a complete finite graph, so an
        unreachable room is withheld this tick rather than given a
        fabricated weight. It comes back as soon as the map connects it.

    Raises:
        ValueError: If ``centroids`` is empty. There is no instance over no
            rooms, and returning a degenerate one would hide the real
            failure (the mapper has not produced a room yet).
    """
    if not centroids:
        raise ValueError("build_instance needs at least one room centroid")
    t0 = time.perf_counter()

    ids, graph = passable_graph(cost)
    nodes, dropped = room_nodes(world, cost, centroids, snap_radius_m, ids=ids)

    depot_node: Optional[RoomNode] = None
    if depot_xy is not None:
        gx, gy = world.world_to_grid(float(depot_xy[0]), float(depot_xy[1]))
        cell = snap_cell(ids, gx, gy, max(1, int(round(snap_radius_m / world.resolution))))
        if cell is not None:
            x, y = world.grid_to_world(cell[0], cell[1])
            depot_node = RoomNode(pid=-1, cell=(int(cell[0]), int(cell[1])),
                                  xy=(float(x), float(y)),
                                  snapped=(cell[0], cell[1]) != (gx, gy))

    all_nodes = list(nodes) + ([depot_node] if depot_node is not None else [])
    if not all_nodes:
        raise ValueError("no room centroid was reachable on this grid")
    depot = len(all_nodes) - 1 if depot_node is not None else 0

    full = cost_matrix(world, graph, ids, [nd.cell for nd in all_nodes])
    if preferred_cost is not None:
        full = prefer_cost_matrix(world, full, np.asarray(preferred_cost, dtype=float),
                                  [nd.cell for nd in all_nodes])

    # RPT* needs a complete finite graph. Keep the depot and everything it
    # can reach; withhold the rest and say which.
    reach = np.isfinite(full[depot])
    reach[depot] = True
    keep = [i for i in range(len(all_nodes)) if reach[i]]
    # A pair that is finite from the depot but infinite to each other cannot
    # happen on an undirected graph (reachability is an equivalence class),
    # but assert it rather than trusting it: a NaN here is a silent wrong tour.
    sub = full[np.ix_(keep, keep)]
    if not np.isfinite(sub).all():
        finite_rows = np.isfinite(sub).all(axis=1)
        keep = [keep[i] for i in range(len(keep)) if finite_rows[i]]
        sub = full[np.ix_(keep, keep)]

    dropped = dropped + [all_nodes[i].pid for i in range(len(all_nodes))
                         if i not in keep and all_nodes[i].pid >= 0]
    kept_nodes = [all_nodes[i] for i in keep]
    depot_idx = keep.index(depot)

    units = "metres"
    C = np.array(sub, dtype=np.float64, copy=True)
    if preferred_cost is not None and len(kept_nodes) > 2:
        # A preferred-clearance detour can cost more than two body-clear legs via a third node.
        # Zero is a real edge between coincident goals, not SciPy's usual dense no-edge marker.
        paths = floyd_warshall(csgraph_from_dense(C, null_value=np.inf), directed=False)
        paths = (paths + paths.T) * 0.5
        C = np.where(np.isclose(C, paths, rtol=1e-12, atol=0.0), C, paths)
    if leaves:
        leaf = np.array([max(0.0, float(leaves.get(nd.pid, 0.0))) if nd.pid >= 0 else 0.0
                         for nd in kept_nodes], dtype=np.float64)
        C = C + leaf[:, None] + leaf[None, :]
        np.fill_diagonal(C, 0.0)
    if cruise_speed_mps and cruise_speed_mps > 0.0:
        C = C / float(cruise_speed_mps)
        units = "seconds"
        if (search_time_s and search_time_s > 0.0) or service_s:
            budget = np.full(C.shape[1], max(0.0, float(search_time_s or 0.0)))
            if service_s:
                for i, nd in enumerate(kept_nodes):
                    if nd.pid >= 0 and nd.pid in service_s:
                        budget[i] = max(0.0, float(service_s[nd.pid]))
            budget[depot_idx] = 0.0
            C = C + budget[None, :]
            np.fill_diagonal(C, 0.0)

    p = np.zeros(len(kept_nodes), dtype=np.float64)
    for i, nd in enumerate(kept_nodes):
        if nd.pid < 0:
            continue
        base = float(probs.get(nd.pid, 0.0))
        if frontier_weight > 0.0 and frontier_counts is not None:
            fr = min(1.0, float(frontier_counts.get(nd.pid, 0)) / 4.0)
            base = (1.0 - frontier_weight) * base + frontier_weight * fr
        p[i] = base
    np.clip(p, 0.0, float(p_clamp), out=p)

    inst = HppPtInstance(
        C=C,
        p=p,
        depot=int(depot_idx),
        index_to_pid=tuple(int(nd.pid) for nd in kept_nodes),
        nodes=tuple(kept_nodes),
        units=units,
        build_ms=float((time.perf_counter() - t0) * 1e3),
    )
    return inst, sorted(set(dropped))


# -- in-room sweep goals --------------------------------------------------
@dataclass(frozen=True)
class FrontierCluster:
    """One unscanned boundary, with the cells it is made of.

    Attributes:
        size: How many frontier cells the cluster holds.
        cell: ``(gx, gy)`` of the goal that stands for the cluster: its
            member cell nearest the centroid, snapped onto the passable
            graph -- the cell a planner will accept as a goal.
        rows: Row index of every member cell.
        cols: Column index of every member cell, same order. Kept so a
            caller can ask which room the cluster lies in by the same
            majority vote ``room_stats.count_frontier_clusters`` uses,
            without extracting the frontier a second time.
    """

    size: int
    cell: Tuple[int, int]
    rows: np.ndarray
    cols: np.ndarray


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


def in_room_frontier_goals(world: OccupancyGrid2D,
                           cost: np.ndarray,
                           room_mask: np.ndarray,
                           min_cluster_cells: int = 4,
                           ids: Optional[np.ndarray] = None
                           ) -> List[Tuple[float, float]]:
    """Where to look next INSIDE one room, largest unscanned region first.

    Size alone is the wrong order from a robot's point of view -- it sent the
    Gibson agent across a swept room to a big cluster behind it -- so the
    ObjectNav sweep uses
    :func:`~sparx_agency.core.planning.exploration.frontier_ranking.ranked_frontier_goals`
    instead. This stays as the pose-free ordering for callers that have no
    robot to rank from, and as the definition the scene-graph count matches.

    Computed with four array shifts rather than
    ``core/planning/exploration/frontier.py``, whose pure-Python double loop
    over 82600 cells is far too slow to run in a control tick.

    Args:
        world: The BEV grid.
        cost: The planner's cost array, used only to place each goal on a
            cell the planner accepts.
        room_mask: ``(H, W)`` bool, True inside the room. The mask is the
            only thing keeping the aircraft in the room: every goal comes
            from inside it, so the sweep cannot walk out through a door.
        min_cluster_cells: Clusters smaller than this are noise and dropped.
        ids: The index image from :func:`passable_graph`, if already built.

    Returns:
        World ``(x, y)`` goals, largest cluster first, each on a passable
        cell. Empty when the room has no unscanned boundary left.
    """
    if ids is None:
        ids, _ = passable_graph(cost)
    clusters = frontier_cluster_cells(world, room_mask, ids, min_cluster_cells)
    clusters.sort(key=lambda t: -t[0])
    return [tuple(float(v) for v in world.grid_to_world(gx, gy))
            for _, (gx, gy) in clusters]
