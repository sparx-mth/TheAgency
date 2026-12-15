import math

import numpy as np
import pytest

from sparx_agency.core.common.types import Intrinsics
from sparx_agency.core.planning.environment import OccupancyGrid2D, OccupancyGrid2DParams
from sparx_agency.core.planning.exploration.falcon.params import FalconParams
from sparx_agency.core.planning.exploration.fleet import FREE, OCCUPIED, UNKNOWN
from sparx_agency.core.planning.exploration.fleet.falcon_step import FleetFalconStep
from sparx_agency.core.planning.exploration.fleet.grid_merge import TERNARY
from sparx_agency.core.planning.objnav.types.camera import CameraSpec
from sparx_agency.core.planning.objnav.types.pose import AgentPose
from sparx_agency.core.planning.planners.astar.params import WeightedAStarParams

RES = 0.1
CAMERA = CameraSpec(Intrinsics(48, 48, 31.25, 31.25, 24, 24), 1.2, 0.1, 10.0)


def stepper():
    return FleetFalconStep(FalconParams(planning_deadline_s=10, cell_size_m=2.0, scope_radius_m=3.0),
                           WeightedAStarParams(inflate_radius_m=0.2, inflate_floor_m=0.2), body_radius_m=0.2)


def world_of(grid):
    return OccupancyGrid2D(grid, OccupancyGrid2DParams(RES, 0.0, 0.0, "world"), values=TERNARY)


def corridor(open_end=True):
    """A 12 m x 1.6 m corridor, walled; the far end open to unknown space or sealed."""
    grid = np.full((40, 160), UNKNOWN, np.int8)
    grid[12:28, 10:130] = OCCUPIED
    grid[14:26, 12:128] = FREE
    if open_end:
        grid[14:26, 128:130] = FREE
    return world_of(grid)


def open_room():
    grid = np.full((80, 80), UNKNOWN, np.int8)
    grid[25:55, 25:55] = FREE
    return world_of(grid)


def test_frontiers_in_the_disc_give_a_local_falcon_target():
    result = stepper().plan(open_room(), AgentPose(4.0, 4.0, 0, 0), CAMERA, 1.6, [], [], 0)
    assert result.status == "planned", result.diagnostics
    assert result.target.source == "falcon" and result.target.view is not None
    assert len(result.target.path) >= 1


def test_a_far_frontier_is_reached_by_relocating_along_free_space():
    world = corridor()
    result = stepper().plan(world, AgentPose(1.6, 2.0, 0, 0), CAMERA, 1.6, [], [], 0)
    assert result.status == "relocating"
    assert result.target.xy[0] > 12.0
    for x, y in result.target.path:
        gx, gy = world.world_to_grid(x, y)
        assert world.grid[gy, gx] == FREE


def test_a_peer_claim_on_the_only_frontier_leaves_nothing_to_do():
    claim = [((12.85, 2.0), 1.5)]
    result = stepper().plan(corridor(), AgentPose(1.6, 2.0, 0, 0), CAMERA, 1.6, claim, [], 0)
    assert result.status == "exhausted" and result.target is None


def test_a_sealed_map_is_exhausted():
    result = stepper().plan(corridor(open_end=False), AgentPose(1.6, 2.0, 0, 0), CAMERA, 1.6, [], [], 0)
    assert result.status == "exhausted"


def test_a_drone_pressed_against_a_wall_can_still_plan_its_way_out():
    """Video run 2026-12-14: after a bump d1 sat 0.2 m from a wall, inside the standoff, for 200 s
    in "waiting": every cell around it was lethal, so nothing was reachable."""
    world = corridor()
    hugging = AgentPose(6.0, 1.45, 0, 0)               # 0.05 m from the corridor's south wall face
    gx, gy = world.world_to_grid(hugging.x, hugging.y)
    assert world.grid[gy, gx] == FREE
    hospital_margins = FleetFalconStep(FalconParams(planning_deadline_s=10, cell_size_m=2.0, scope_radius_m=3.0),
                                       WeightedAStarParams(inflate_radius_m=0.3, inflate_floor_m=0.3),
                                       body_radius_m=0.3)
    result = hospital_margins.plan(world, hugging, CAMERA, 1.6, [], [], 0)
    assert result.target is not None, result.status


def test_a_peer_hovering_in_the_only_way_out_is_not_flown_through():
    world = corridor()
    free = stepper().plan(world, AgentPose(1.6, 2.0, 0, 0), CAMERA, 1.6, [], [], 0)
    assert free.status == "relocating"
    blocked = stepper().plan(world, AgentPose(1.6, 2.0, 0, 0), CAMERA, 1.6, [], [], 0, avoid=[(7.0, 2.0)])
    assert blocked.target is None or all(math.dist(p, (7.0, 2.0)) >= 0.8 for p in blocked.target.path)


def test_a_peer_right_beside_the_drone_does_not_trap_it():
    world = open_room()
    result = stepper().plan(world, AgentPose(4.0, 4.0, 0, 0), CAMERA, 1.6, [], [], 0, avoid=[(4.3, 4.0)])
    assert result.target is not None, result.status


def test_a_rejected_global_target_is_not_offered_again():
    step = stepper()
    world = corridor()
    first = step.plan(world, AgentPose(1.6, 2.0, 0, 0), CAMERA, 1.6, [], [], 0)
    step.retire(first.target, rejected=True)
    second = step.plan(world, AgentPose(1.6, 2.0, 0, 0), CAMERA, 1.6, [], [], 1)
    assert second.target is None or math.dist(second.target.xy, first.target.xy) >= 0.3
