"""One planning decision for a drone on the fleet's merged map.

Local: a bounded FALCON transaction in a disc around the drone, with peers'
claims and failures excluded. Global: when the disc holds nothing useful, the
nearest reachable frontier anywhere on the merged map that no peer has claimed.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from types import SimpleNamespace
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import binary_dilation, label
from skimage.graph import MCP_Geometric

from sparx_agency.core.planning.environment import OccupancyGrid2D
from sparx_agency.core.planning.exploration.falcon.params import FalconParams
from sparx_agency.core.planning.exploration.falcon.planner import FalconPlanner
from sparx_agency.core.planning.objnav.types.camera import CameraSpec
from sparx_agency.core.planning.objnav.types.pose import AgentPose
from sparx_agency.core.planning.planners.astar.cost_grid_2d import assemble_cost_grid, build_cost_fields
from sparx_agency.core.planning.planners.astar.params import WeightedAStarParams

Point = Tuple[float, float]
ESCAPE_COST = 50.0   # per cell, against ~1 in the open: leave the standoff by the shortest way
PEER_CLEARANCE_M = 0.8   # two 0.26 m half widths plus room for both to be off their paths
LOCAL_DEAD_ENDS = ("frontiers_exhausted", "no_useful_reachable_frontiers", "guidance_unreachable",
                   "local_order_unreachable", "viewpoints_unreachable")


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

    def safe_cost(self, world: OccupancyGrid2D, start: Point, avoid: Sequence[Point] = ()) -> np.ndarray:
        fields = build_cost_fields(world, self.cost_params)
        cost = assemble_cost_grid(fields, self.cost_params, self.cost_params.inflate_floor_m)[0].copy()
        cost[fields.soft_clearance <= self.body_radius_m] = np.inf
        yy, xx = np.ogrid[:world.grid.shape[0], :world.grid.shape[1]]
        for px, py in avoid:   # peers move: a disk at their current pose, never baked into the map
            cx, cy = world.world_to_grid(px, py)
            cost[(xx - cx) ** 2 + (yy - cy) ** 2 <= (PEER_CLEARANCE_M / world.resolution) ** 2] = np.inf
        gx, gy = world.world_to_grid(*start)
        if world.in_bounds(gx, gy) and world.grid[gy, gx] == world.values.free:
            cost[gy, gx] = 1.0   # the drone's own cell, even inside the standoff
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
             step: int, prefer_global: bool = False, avoid: Sequence[Point] = ()) -> StepResult:
        """prefer_global skips the local disc: the caller's way out of a run of in-place viewpoints.
        avoid: peers' current positions, kept PEER_CLEARANCE_M clear."""
        cost = self.safe_cost(world, (pose.x, pose.y), avoid)
        if prefer_global:
            local = StepResult("in_place_limit", None, {})
        else:
            local = self._local(world, cost, pose, camera, band_top_m, claimed, peer_rejected, step)
        if local.status != "planned" and (prefer_global or local.status in LOCAL_DEAD_ENDS):
            far = self._nearest_frontier(world, cost, (pose.x, pose.y), claimed, peer_rejected)
            if far is not None:
                return StepResult("relocating", far, local.diagnostics)
            return StepResult("exhausted", None, local.diagnostics)
        return local

    def retire(self, target: Target, rejected: bool) -> None:
        if target.view is not None:
            self.planner.retire(target.view, rejected=rejected)
        else:
            (self.planner.rejected if rejected else self.planner.visited).append((target.xy, target.yaw))

    def _local(self, world, cost, pose, camera, band_top_m, claimed, peer_rejected, step) -> StepResult:
        self.planner.set_peer_constraints(claimed, peer_rejected)
        self.planner.observe(world)
        gx, gy = world.world_to_grid(pose.x, pose.y)
        yy, xx = np.ogrid[:world.grid.shape[0], :world.grid.shape[1]]
        radius = self.planner.params.scope_radius_m / world.resolution
        scope = (xx - gx) ** 2 + (yy - gy) ** 2 <= radius ** 2
        observation = SimpleNamespace(pose=pose, camera=camera, step=step, action_spec=self.motion)
        result = self.planner.plan(world, cost, scope, observation, band_top_m)
        if result.status != "planned":
            return StepResult(result.status, None, result.diagnostics)
        view = result.viewpoints[0]
        path = tuple(world.grid_to_world(*c) for c in result.routes[0][1:])
        xy = world.grid_to_world(*view.cell)
        return StepResult("planned", Target(xy, view.yaw, path or (xy,), view, "falcon"), result.diagnostics)

    def _nearest_frontier(self, world, cost, start, claimed, peer_rejected) -> Optional[Target]:
        edges = self._frontier_edges(world)
        # The safe cost keeps the body off unknown space, so the goal is the nearest
        # safe free cell within a body radius of a frontier, not the frontier cell.
        reach = int(math.ceil(self.body_radius_m / world.resolution)) + 2
        free = world.grid == world.values.free
        frontier = free & binary_dilation(edges, iterations=reach) & np.isfinite(cost)
        frontier &= ~self._blocked_mask(world, claimed, peer_rejected)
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
        gy_goal, gx_goal = np.unravel_index(np.argmin(np.where(reachable, distances, np.inf)), distances.shape)
        cells = mcp.traceback((int(gy_goal), int(gx_goal)))
        path = _thin(tuple(world.grid_to_world(c[1], c[0]) for c in cells[1:]), spacing_m=1.0)
        goal = world.grid_to_world(int(gx_goal), int(gy_goal))
        last = path[-2] if len(path) > 1 else start
        yaw = math.atan2(goal[1] - last[1], goal[0] - last[0])
        return Target(goal, yaw, path or (goal,), None, "frontier")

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


def _thin(points: Tuple[Point, ...], spacing_m: float) -> Tuple[Point, ...]:
    """Keep a point every `spacing_m` along a cell-by-cell path, always the last."""
    if not points:
        return points
    kept: List[Point] = [points[0]]
    for point in points[1:-1]:
        if math.dist(point, kept[-1]) >= spacing_m:
            kept.append(point)
    if points[-1] != kept[-1]:
        kept.append(points[-1])
    return tuple(kept)
