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


def wide_corridor(west_open):
    """A 12 m x 3 m corridor open to unknown space at the east end, and at the west end if asked."""
    grid = np.full((60, 160), UNKNOWN, np.int8)
    grid[13:47, 10:130] = OCCUPIED
    grid[15:45, 12:128] = FREE
    grid[15:45, 128:130] = FREE
    if west_open:
        grid[15:45, 10:12] = FREE
    return world_of(grid)


def test_a_frontier_a_peer_is_clearly_closer_to_is_left_to_it():
    """Run 20261215_113413: both drones relocated across each other's mapped ground at once."""
    world = wide_corridor(west_open=True)
    alone = stepper().plan(world, AgentPose(5.0, 3.0, 0, 0), CAMERA, 1.6, [], [], 0)
    assert alone.status == "relocating" and alone.target.xy[0] < 3.0
    with_peer = stepper().plan(world, AgentPose(5.0, 3.0, 0, 0), CAMERA, 1.6, [], [], 0, avoid=[(2.0, 2.1)])
    assert with_peer.status == "relocating" and with_peer.target.xy[0] > 12.0


def test_a_drone_still_relocates_when_a_peer_is_closer_to_every_frontier():
    world = wide_corridor(west_open=False)
    result = stepper().plan(world, AgentPose(2.0, 3.6, 0, 0), CAMERA, 1.6, [], [], 0, avoid=[(11.5, 2.1)])
    assert result.status == "relocating" and result.target.xy[0] > 12.0


def test_a_rejected_global_target_is_not_offered_again():
    step = stepper()
    world = corridor()
    first = step.plan(world, AgentPose(1.6, 2.0, 0, 0), CAMERA, 1.6, [], [], 0)
    step.retire(first.target, rejected=True)
    second = step.plan(world, AgentPose(1.6, 2.0, 0, 0), CAMERA, 1.6, [], [], 1)
    assert second.target is None or math.dist(second.target.xy, first.target.xy) >= 0.3


def room_with_a_sealed_way_in():
    """A 4 m room whose 0.3 m gap to the open map is narrower than the margins allow."""
    grid = np.full((80, 120), UNKNOWN, np.int8)
    grid[10:50, 10:50] = OCCUPIED
    grid[12:48, 12:48] = FREE
    grid[10:50, 50:110] = FREE            # the open map beyond the room's east wall
    grid[10:50, 108:110] = UNKNOWN
    grid[29:32, 48:50] = FREE             # the gap: 0.3 m, under the 0.4 m the margins need
    return world_of(grid)


def test_our_own_flown_line_through_a_sealed_gap_is_a_way_out():
    """Run 20261215_123710: furniture mapped after entry sealed the gap the drone had come in by."""
    world = room_with_a_sealed_way_in()
    inside = AgentPose(3.0, 3.05, 0, 0)
    assert stepper().plan(world, inside, CAMERA, 1.6, [], [], 0, prefer_global=True).status == "exhausted"
    flown = np.zeros(world.grid.shape, bool)
    flown[30, 30:70] = True               # the line our centre flew in by, through the gap
    result = stepper().plan(world, inside, CAMERA, 1.6, [], [], 0, prefer_global=True, flown=flown)
    assert result.status == "relocating" and result.target.xy[0] > 5.0


def test_a_flown_line_is_not_preferred_over_an_open_way():
    world = corridor()
    flown = np.zeros(world.grid.shape, bool)
    flown[15, 12:128] = True              # hugging the south wall, inside the standoff
    result = stepper().plan(world, AgentPose(1.6, 2.0, 0, 0), CAMERA, 1.6, [], [], 0, flown=flown)
    assert result.status == "relocating"
    assert all(abs(y - 2.0) < 0.25 for _, y in result.target.path[1:-1])


def test_a_blocked_region_on_the_only_frontier_leaves_nothing_to_do():
    step = stepper()
    step.block_region((12.85, 2.0), 1.5)
    result = step.plan(corridor(), AgentPose(1.6, 2.0, 0, 0), CAMERA, 1.6, [], [], 0)
    assert result.status == "exhausted" and result.target is None


def test_thinning_keeps_the_turn_where_a_straight_leg_would_clip_a_door_jamb():
    """Run 20261215_145409: 1 m spacing joined both sides of a door by a leg 0.15 m off the jamb."""
    from skimage.draw import line
    from sparx_agency.core.planning.exploration.fleet.falcon_step import _thin
    cost = np.ones((10, 10))
    cost[0:5, 4] = np.inf                                            # the jamb, rows 0-4
    over_the_jamb_and_back = [(3, 2), (4, 2), (5, 3), (6, 4), (5, 5), (4, 6), (3, 6)]
    kept = _thin(over_the_jamb_and_back, cost, spacing_cells=10)
    assert kept[-1] == (3, 6) and len(kept) > 1
    legs = zip([(3, 2)] + kept, kept)
    assert all(np.isfinite(cost[line(*a, *b)]).all() for a, b in legs)


def test_thinning_an_open_straight_run_keeps_one_point_per_spacing():
    from sparx_agency.core.planning.exploration.fleet.falcon_step import _thin
    run = [(0, c) for c in range(25)]
    assert _thin(run, np.ones((3, 30)), spacing_cells=10) == [(0, 10), (0, 20), (0, 24)]


def test_an_unknown_speck_in_a_doorway_does_not_seal_it():
    """Run 20261215_161401: one unknown cell in a 0.9 m door closed the room d2 was in for 5 minutes."""
    grid = np.zeros((60, 60), np.int8)
    grid[29:31, :] = 100
    grid[29:31, 26:35] = 0                       # a 0.9 m doorway in a wall across the room
    grid[30, 30] = -1                            # the speck the camera never filled, mid-door
    grid[59, :] = -1                             # the only frontier, beyond the door
    world = OccupancyGrid2D(grid, OccupancyGrid2DParams(0.1, 0.0, 0.0, "world"), values=TERNARY)
    step = FleetFalconStep(FalconParams(planning_deadline_s=5, cell_size_m=2.0, scope_radius_m=1.0),
                           WeightedAStarParams(inflate_radius_m=0.2, inflate_floor_m=0.2), body_radius_m=0.26)
    result = step.plan(world, AgentPose(3.0, 1.0, 0, 0), CAMERA, 1.6, [], [], 0, prefer_global=True)
    assert result.status == "relocating" and result.target.xy[1] > 4.0


def outside_band(world, xy, band_m):
    width_m, height_m = world.grid.shape[1] * RES, world.grid.shape[0] * RES
    return band_m <= xy[0] <= width_m - band_m and band_m <= xy[1] <= height_m - band_m


def test_a_frontier_in_the_map_edge_band_is_never_a_target():
    """20.12 night (n04_on): a drone sat 2.5 min at the map edge, where OwnMap maps nothing."""
    assert stepper().plan(corridor(), AgentPose(1.6, 2.0, 0, 0), CAMERA, 1.6, [], [], 0).status == "relocating"
    banded = stepper().plan(corridor(), AgentPose(1.6, 2.0, 0, 0), CAMERA, 1.6, [], [], 0, edge_band_m=3.5)
    assert banded.status == "exhausted" and banded.target is None


def test_a_frontier_outside_the_explore_box_is_never_a_target():
    box = (0.0, 0.0, 10.0, 4.0)   # the corridor's open end at x 12.8 m lies outside
    boxed = stepper().plan(corridor(), AgentPose(1.6, 2.0, 0, 0), CAMERA, 1.6, [], [], 0, explore_box=box)
    assert boxed.status == "exhausted" and boxed.target is None


def test_a_drone_outside_the_explore_box_plans_its_way_back_in():
    grid = np.full((100, 200), UNKNOWN, np.int8)
    grid[20:80, 5:150] = FREE
    box = (10.0, 0.0, 20.0, 10.0)
    result = stepper().plan(world_of(grid), AgentPose(5.0, 5.0, 0, 0), CAMERA, 1.6, [], [], 0, explore_box=box)
    assert result.target is not None, result.status
    assert box[0] <= result.target.xy[0] <= box[2] and box[1] <= result.target.xy[1] <= box[3]


def test_a_drone_inside_the_edge_band_plans_its_way_back_in():
    grid = np.full((100, 200), UNKNOWN, np.int8)
    grid[20:80, 5:150] = FREE
    world = world_of(grid)
    result = stepper().plan(world, AgentPose(1.0, 5.0, 0, 0), CAMERA, 1.6, [], [], 0, edge_band_m=2.0)
    assert result.target is not None, result.status
    assert outside_band(world, result.target.xy, 2.0)
