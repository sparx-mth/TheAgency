"""One planning decision for a drone on the fleet's merged map.

Local: a bounded FALCON transaction in a disc around the drone, with peers'
claims and failures excluded. Global: when the disc holds nothing useful, the
nearest reachable frontier anywhere on the merged map that no peer has claimed
and no peer is clearly closer to.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from types import SimpleNamespace
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import binary_dilation, label
from skimage.draw import line
from skimage.graph import MCP_Geometric

from sparx_agency.core.planning.environment import OccupancyGrid2D
from sparx_agency.core.planning.exploration.falcon.params import FalconParams
from sparx_agency.core.planning.exploration.falcon.planner import FalconPlanner
from sparx_agency.core.planning.exploration.fleet.own_map import Box
from sparx_agency.core.planning.objnav.types.camera import CameraSpec
from sparx_agency.core.planning.objnav.types.pose import AgentPose
from sparx_agency.core.planning.planners.astar.cost_grid_2d import assemble_cost_grid, build_cost_fields
from sparx_agency.core.planning.planners.astar.params import WeightedAStarParams

Point = Tuple[float, float]
ESCAPE_COST = 50.0   # per cell, against ~1 in the open: leave the standoff by the shortest way
# Run 20261215_123710: mapping a room's furniture after entry sealed the gap the drone came in by.
FLOWN_COST = ESCAPE_COST   # our own flown line inside the standoff: a last-resort way out, not a shortcut
PEER_CLEARANCE_M = 0.8   # two 0.26 m half widths plus room for both to be off their paths
# Run 20261215_113413: both drones relocated across each other's mapped ground at once.
PEER_YIELD_RATIO = 0.75  # a frontier is the peer's when its path there is under 3/4 of ours
LOCAL_DEAD_ENDS = ("frontiers_exhausted", "no_useful_reachable_frontiers", "guidance_unreachable",
                   "local_order_unreachable", "viewpoints_unreachable", "start_not_safe")


@dataclass(frozen=True)
class NominalMotion:
    """FALCON prices routes in discrete actions; a continuous flyer passes a nominal step and turn."""
    forward_step_m: float = 0.25
    turn_angle_rad: float = math.radians(30)


@dataclass(frozen=True)
class Target:
    xy: Point
    yaw: float
    path: Tuple[Point, ...]
    view: object = None       # the FALCON Viewpoint, or None for a global frontier
    source: str = "falcon"


@dataclass
class StepResult:
    status: str
    target: Optional[Target] = None
    diagnostics: dict = None


class FleetFalconStep:

    def __init__(self, falcon: FalconParams, cost: WeightedAStarParams, body_radius_m: float,
                 motion: NominalMotion = NominalMotion(), min_relocation_m: float = 1.0,
                 min_frontier_cells: int = 8):
        self.planner = FalconPlanner(falcon)
        self.cost_params = cost
        self.body_radius_m = body_radius_m
        self.motion = motion
        # The level camera never sees the floor within ~1.5 m, so the drone's own
        # surroundings always border unknown; a relocation must actually go somewhere.
        self.min_relocation_m = min_relocation_m
        # Unknown slivers a ray happens to miss beside a wall are not worth a flight.
        self.min_frontier_cells = min_frontier_cells
        self.blocked_regions: List[Tuple[Point, float]] = []

    def block_region(self, xy: Point, radius_m: float) -> None:
        """No target, local or global, inside this disc again: the drone kept pushing into it."""
        self.blocked_regions.append((xy, radius_m))

    def map_cost(self, world: OccupancyGrid2D) -> np.ndarray:
        """Cost of flying each cell for any drone of this body: no peer disks, no own-cell exceptions."""
        fields = build_cost_fields(world, self.cost_params)
        cost = assemble_cost_grid(fields, self.cost_params, self.cost_params.inflate_floor_m)[0].copy()
        cost[fields.soft_clearance <= self.body_radius_m] = np.inf
        return cost

    def safe_cost(self, world: OccupancyGrid2D, start: Point, avoid: Sequence[Point] = (),
                  map_cost: Optional[np.ndarray] = None, flown: Optional[np.ndarray] = None,
                  escape: bool = True) -> np.ndarray:
        """escape=False keeps the standoff lethal around a drone pressed into it: FALCON reads only
        finite-or-not, so an escape cell would be as good as open floor to it."""
        cost = (self.map_cost(world) if map_cost is None else map_cost).copy()
        if flown is not None:
            cost[flown & np.isinf(cost) & (world.grid == world.values.free)] = FLOWN_COST
        yy, xx = np.ogrid[:world.grid.shape[0], :world.grid.shape[1]]
        for px, py in avoid:   # peers move: a disk at their current pose, never baked into the map
            cx, cy = world.world_to_grid(px, py)
            cost[(xx - cx) ** 2 + (yy - cy) ** 2 <= (PEER_CLEARANCE_M / world.resolution) ** 2] = np.inf
        gx, gy = world.world_to_grid(*start)
        if world.in_bounds(gx, gy) and world.grid[gy, gx] == world.values.free:
            cost[gy, gx] = 1.0   # the drone's own cell, even inside the standoff
            if escape:
                self._open_escape(world, cost, gx, gy)
        return cost

    def _open_escape(self, world, cost, gx, gy) -> None:
        """A drone already inside a wall's standoff (after a bump or a back-off) finds every
        neighbour lethal and reports nothing reachable. Near it, free cells cost ESCAPE_COST
        instead of inf: a way out exists, and the cost makes it the shortest one."""
        reach = int(math.ceil((self.body_radius_m + self.cost_params.inflate_floor_m) / world.resolution))
        yy, xx = np.ogrid[:world.grid.shape[0], :world.grid.shape[1]]
        bubble = (xx - gx) ** 2 + (yy - gy) ** 2 <= reach ** 2
        trapped = bubble & np.isinf(cost) & (world.grid == world.values.free)
        cost[trapped] = ESCAPE_COST

    def plan(self, world: OccupancyGrid2D, pose: AgentPose, camera: CameraSpec, band_top_m: float,
             claimed: Sequence[Tuple[Point, float]], peer_rejected: Sequence[Tuple[Point, float]],
             step: int, prefer_global: bool = False, avoid: Sequence[Point] = (),
             flown: Optional[np.ndarray] = None, edge_band_m: float = 0.0,
             explore_box: Optional[Box] = None, prior_scale: Optional[np.ndarray] = None) -> StepResult:
        """prefer_global skips the local disc: the caller's way out of a run of in-place viewpoints.
        avoid: peers' current positions, kept PEER_CLEARANCE_M clear; a frontier a peer is
        clearly closer to is left to it when relocating. flown: cells our centre has passed
        through, kept passable at FLOWN_COST however the map's margins have grown since.
        edge_band_m: no target this close to the map's border; flying through it costs ESCAPE_COST.
        explore_box: outside it, unknown space is planned as wall and known space as the edge band.
        prior_scale: per-cell multiplier on a relocation's path distance (search_prior); None picks the nearest."""
        claimed = tuple(claimed) + tuple(self.blocked_regions)
        outside = _outside(world, explore_box)
        world = _walled_off(self._without_specks(world), outside)
        map_cost = self.map_cost(world)
        cost = self.safe_cost(world, (pose.x, pose.y), avoid, map_cost, flown)
        off_limits = _edge_band(world.grid.shape, edge_band_m / world.resolution) | outside
        cost[off_limits & np.isfinite(cost)] = ESCAPE_COST   # a way back in, never a way through
        if prefer_global:
            local = StepResult("in_place_limit", None, {})
        else:
            # Escape and flown cells are for the cost-weighted global path only: local FALCON
            # treats any finite cell as open and routed along walls from inside a standoff.
            strict = self.safe_cost(world, (pose.x, pose.y), avoid, map_cost, flown=None, escape=False)
            local = self._local(world, strict, pose, camera, band_top_m, claimed, peer_rejected, step, off_limits)
        gx, gy = world.world_to_grid(pose.x, pose.y)
        start_off_limits = world.in_bounds(gx, gy) and off_limits[gy, gx]   # the local scope excludes the start
        dead_end = local.status in LOCAL_DEAD_ENDS or (start_off_limits and local.status == "start_not_safe")
        if local.status != "planned" and (prefer_global or dead_end):
            far = self._nearest_frontier(world, cost, (pose.x, pose.y), claimed, peer_rejected,
                                         self._peer_distances(world, map_cost, avoid), off_limits, prior_scale)
            if far is not None:
                return StepResult("relocating", far, local.diagnostics)
            return StepResult("exhausted", None, local.diagnostics)
        return local

    def retire(self, target: Target, rejected: bool) -> None:
        if target.view is not None:
            self.planner.retire(target.view, rejected=rejected)
        else:
            (self.planner.rejected if rejected else self.planner.visited).append((target.xy, target.yaw))

    def _local(self, world, cost, pose, camera, band_top_m, claimed, peer_rejected, step, off_limits) -> StepResult:
        self.planner.set_peer_constraints(claimed, peer_rejected)
        self.planner.observe(world)
        gx, gy = world.world_to_grid(pose.x, pose.y)
        yy, xx = np.ogrid[:world.grid.shape[0], :world.grid.shape[1]]
        radius = self.planner.params.scope_radius_m / world.resolution
        scope = ((xx - gx) ** 2 + (yy - gy) ** 2 <= radius ** 2) & ~off_limits
        observation = SimpleNamespace(pose=pose, camera=camera, step=step, action_spec=self.motion)
        result = self.planner.plan(world, cost, scope, observation, band_top_m)
        if result.status != "planned":
            return StepResult(result.status, None, result.diagnostics)
        view = result.viewpoints[0]
        path = tuple(world.grid_to_world(*c) for c in result.routes[0][1:])
        xy = world.grid_to_world(*view.cell)
        return StepResult("planned", Target(xy, view.yaw, path or (xy,), view, "falcon"), result.diagnostics)

    def _peer_distances(self, world, map_cost, peers: Sequence[Point]) -> Optional[np.ndarray]:
        """Per cell, the shortest path cost from the nearest peer; None without peers."""
        starts = []
        for px, py in peers:
            gx, gy = world.world_to_grid(px, py)
            if world.in_bounds(gx, gy):
                starts.append((gy, gx))
        if not starts:
            return None
        cost = map_cost.copy()
        for gy, gx in starts:
            cost[gy, gx] = 1.0   # a peer pressed into a wall's standoff still reaches out from it
        distances, _ = MCP_Geometric(np.where(np.isfinite(cost), cost, -1.0), fully_connected=True).find_costs(starts)
        return np.where(np.isfinite(distances) & (distances >= 0), distances, np.inf)

    def _nearest_frontier(self, world, cost, start, claimed, peer_rejected,
                          peer_distances: Optional[np.ndarray] = None,
                          off_limits: Optional[np.ndarray] = None,
                          prior_scale: Optional[np.ndarray] = None) -> Optional[Target]:
        edges = self._frontier_edges(world)
        # The safe cost keeps the body off unknown space, so the goal is the nearest
        # safe free cell within a body radius of a frontier, not the frontier cell.
        reach = int(math.ceil(self.body_radius_m / world.resolution)) + 2
        free = world.grid == world.values.free
        frontier = free & binary_dilation(edges, iterations=reach) & np.isfinite(cost)
        frontier &= ~self._blocked_mask(world, claimed, peer_rejected)
        if off_limits is not None:
            frontier &= ~off_limits
        if not frontier.any():
            return None
        gx, gy = world.world_to_grid(*start)
        mcp = MCP_Geometric(np.where(np.isfinite(cost), cost, -1.0), fully_connected=True)
        distances, _ = mcp.find_costs([(gy, gx)])
        yy, xx = np.ogrid[:world.grid.shape[0], :world.grid.shape[1]]
        far_enough = (xx - gx) ** 2 + (yy - gy) ** 2 >= (self.min_relocation_m / world.resolution) ** 2
        reachable = frontier & far_enough & np.isfinite(distances) & (distances >= 0)
        if not reachable.any():
            return None
        if peer_distances is not None:
            ours = reachable & ~(peer_distances < PEER_YIELD_RATIO * distances)
            if ours.any():   # with every frontier nearer a peer, still fly to one rather than hover idle
                reachable = ours
        score = distances if prior_scale is None else distances * prior_scale
        gy_goal, gx_goal = np.unravel_index(np.argmin(np.where(reachable, score, np.inf)), distances.shape)
        cells = [tuple(c) for c in mcp.traceback((int(gy_goal), int(gx_goal)))]
        kept = _thin(cells, cost, spacing_cells=1.0 / world.resolution)
        path = tuple(world.grid_to_world(c[1], c[0]) for c in kept)
        goal = world.grid_to_world(int(gx_goal), int(gy_goal))
        last = path[-2] if len(path) > 1 else start
        yaw = math.atan2(goal[1] - last[1], goal[0] - last[0])
        return Target(goal, yaw, path or (goal,), None, "frontier")

    def _without_specks(self, world: OccupancyGrid2D) -> OccupancyGrid2D:
        """Unknown blobs under min_frontier_cells, walled in by known cells, planned as free. One in a
        doorway sealed it as a wall and drew in-place views at it (run 20261215_161401, d2 for 5 min)."""
        unknown = world.grid == world.values.unknown
        labels, count = label(unknown, structure=np.ones((3, 3), bool))
        if count == 0:
            return world
        sizes = np.bincount(labels.ravel())
        speck = sizes < self.min_frontier_cells
        speck[0] = False
        if not speck.any():
            return world
        grid = np.array(world.grid, copy=True)
        grid[speck[labels]] = world.values.free
        return OccupancyGrid2D(grid, world.params, values=world.values)

    def _frontier_edges(self, world) -> np.ndarray:
        """Free cells touching unknown, in connected runs of at least min_frontier_cells."""
        free = world.grid == world.values.free
        edges = free & binary_dilation(world.grid == world.values.unknown)
        labels, count = label(edges, structure=np.ones((3, 3), bool))
        if count == 0:
            return edges
        sizes = np.bincount(labels.ravel())
        keep = sizes >= self.min_frontier_cells
        keep[0] = False
        return keep[labels]

    def _blocked_mask(self, world, claimed, peer_rejected) -> np.ndarray:
        yy, xx = np.ogrid[:world.grid.shape[0], :world.grid.shape[1]]
        mask = np.zeros(world.grid.shape, bool)
        tried = list(peer_rejected) + list(self.planner.rejected) + list(self.planner.visited)
        blocked = list(claimed) + [(xy, 0.5) for xy, _ in tried]
        for (x, y), radius_m in blocked:
            cx, cy = world.world_to_grid(x, y)
            mask |= (xx - cx) ** 2 + (yy - cy) ** 2 <= (radius_m / world.resolution) ** 2
        return mask


def _outside(world: OccupancyGrid2D, box: Optional[Box]) -> np.ndarray:
    """Cells whose centre lies outside box; none without one."""
    if box is None:
        return np.zeros(world.grid.shape, bool)
    x_min, y_min, x_max, y_max = box
    rows, cols = np.indices(world.grid.shape)
    x = world.params.origin_x + (cols + 0.5) * world.resolution
    y = world.params.origin_y + (rows + 0.5) * world.resolution
    return (x < x_min) | (x > x_max) | (y < y_min) | (y > y_max)


def _walled_off(world: OccupancyGrid2D, outside: np.ndarray) -> OccupancyGrid2D:
    """Unknown space outside the box as wall: no frontier, no view worth taking, no way through."""
    hidden = outside & (world.grid == world.values.unknown)
    if not hidden.any():
        return world
    grid = np.array(world.grid, copy=True)
    grid[hidden] = world.values.occupied
    return OccupancyGrid2D(grid, world.params, values=world.values)


def _edge_band(shape: Tuple[int, int], width_cells: float) -> np.ndarray:
    """Cells within width_cells of the grid's border."""
    rows, cols = np.ogrid[:shape[0], :shape[1]]
    from_edge = np.minimum(np.minimum(rows, shape[0] - 1 - rows), np.minimum(cols, shape[1] - 1 - cols))
    return from_edge < width_cells


def _thin(cells: List[Tuple[int, int]], cost: np.ndarray, spacing_cells: float) -> List[Tuple[int, int]]:
    """Cells to fly between, start excluded: one every `spacing_cells`, and sooner where the straight
    leg would enter a wall's standoff the cell-by-cell path stays out of (run 20261215_145409)."""
    if len(cells) < 2:
        return cells[1:]
    kept, anchor = [], 0
    for i in range(1, len(cells) - 1):
        too_far = math.dist(cells[anchor], cells[i + 1]) > spacing_cells
        if too_far or not _leg_as_safe(cells, cost, anchor, i + 1):
            kept.append(cells[i])
            anchor = i
    kept.append(cells[-1])
    return kept


def _leg_as_safe(cells: List[Tuple[int, int]], cost: np.ndarray, start: int, end: int) -> bool:
    leg = cost[line(*cells[start], *cells[end])]
    path = cost[tuple(np.array(cells[start:end + 1]).T)]
    return bool(np.isfinite(leg).all()) and (leg.max() < ESCAPE_COST or leg.max() <= path.max())
