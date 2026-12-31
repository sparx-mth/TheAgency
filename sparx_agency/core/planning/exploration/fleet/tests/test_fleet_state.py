import math

import numpy as np
import pytest

from sparx_agency.core.planning.environment import OccupancyGrid2DParams
from sparx_agency.core.planning.exploration.fleet import (
    FREE, Capabilities, ClaimBoard, Detection, DetectionBoard, FailedViewpoint, FleetState, GridPatch,
    Intent, PoseReport, RegionDone, SharedGrid, Status)


def fleet(own="R1"):
    grid = SharedGrid((8, 8), OccupancyGrid2DParams(0.1, 0.0, 0.0))
    return FleetState(own, grid, ClaimBoard(own), DetectionBoard(merge_radius_m=1.0))


def rooster(drone_id):
    return Capabilities(drone_id, "rooster", math.radians(90), 5.0, 1.2, 1.0, 0.25)


def test_every_message_type_lands_in_its_board():
    state = fleet()
    state.ingest(rooster("R2"))
    state.ingest(PoseReport("R2", 1.0, 1.0, 2.0, 1.2, 0.0))
    state.ingest(Status("R2", 1.0, "exploring"))
    state.ingest(GridPatch("R2", 1.0, 0.1, (0, 0), np.full((1, 1), FREE, np.int8)))
    state.ingest(Intent("R2", 1.0, 3.0, 3.0, 0.0))
    state.ingest(FailedViewpoint("R2", 1.0, 4.0, 4.0, 0.0))
    state.ingest(Detection("R2", 1.0, "barrel", 5.0, 5.0, 0.5, 0.9))
    state.ingest(RegionDone("R2", 1.0, "room_3"))
    assert state.peers() == {"R2"}
    assert state.grid.merged().grid[0, 0] == FREE
    assert state.claims.claimed(now_s=2.0) == [((3.0, 3.0), 1.0)]
    assert state.claims.peer_rejected(now_s=2.0) == [((4.0, 4.0), 0.0)]
    assert state.detections.found("barrel", 0.5)[0].seen_by == {"R2"}
    assert state.region_done("room_3") and not state.region_done("room_4")


def test_a_peer_mapped_as_an_obstacle_does_not_block_this_drone():
    """Overnight P2: d1 mapped d2's body as occupied; merged, it made d2's own cell occupied
    and d2 sat in start_not_safe for the rest of the run."""
    state = fleet("d2")
    ghost = np.full((1, 1), 100, np.int8)
    state.ingest(GridPatch("d1", 1.0, 0.1, (4, 4), ghost))     # d1 saw d2's body at cell (4, 4)
    assert state.grid.merged().grid[4, 4] == 100
    state.mark_trail("d2", 0.45, 0.45)                          # d2 itself is there
    planning = state.planning_grid()
    assert planning.grid[4, 4] == 0
    assert state.grid.merged().grid[4, 4] == 100, "the shared layers stay as received"


def test_a_wall_passed_at_standoff_keeps_its_face():
    """Toy two-room run: a 0.3 m trail freed a pillar's face where drones passed 0.26 m from it,
    and FALCON circled the pillar's unknown inside for 70 s."""
    state = fleet("d1")
    wall = np.zeros((8, 8), np.int8)
    wall[:, 0] = 100                                       # the wall's face: cells x 0.0-0.1 m
    state.ingest(GridPatch("d1", 1.0, 0.1, (0, 0), wall))
    for y in (0.15, 0.35, 0.55):
        state.mark_trail("d2", 0.30, y)   # 0.25 m from the wall cells' centres: standoff plus a cell of map blur
    assert (state.planning_grid().grid[:, 0] == 100).all()


def test_a_wall_this_drone_grazed_keeps_its_face_in_its_own_layer_and_the_plan():
    """28.12 streets: R1 flew 0.1 m from a room's wall, its own trail freed the face, and FALCON chased the
    wall's unknown inside for 70 s. A camera never sees its own drone, so its own trail frees nothing."""
    state = fleet("d1")
    own_layer = np.zeros((8, 8), np.int8)
    own_layer[:, 0] = 100
    for y in (0.15, 0.35, 0.55):
        state.mark_trail("d1", 0.12, y)   # grazing: the trail covers the face cells' centres
    state.erase_others_trails(own_layer, "d1")
    assert (own_layer[:, 0] == 100).all()
    state.grid.replace_layer("d1", own_layer)
    assert (state.planning_grid().grid[:, 0] == 100).all()


def test_this_drone_seen_in_a_peer_layer_is_freed_but_not_in_its_own():
    state = fleet("d1")
    seen = np.zeros((8, 8), np.int8)
    seen[4, 4] = 100
    state.ingest(GridPatch("d2", 1.0, 0.1, (0, 0), seen))   # d2's camera saw d1's body
    state.mark_trail("d1", 0.45, 0.45)
    assert state.planning_grid().grid[4, 4] == 0
    own = seen.copy()
    state.erase_others_trails(own, "d1")
    assert own[4, 4] == 100


def test_peer_pose_reports_extend_the_trail_and_far_cells_keep_their_walls():
    state = fleet("d1")
    state.ingest(GridPatch("d1", 1.0, 0.1, (0, 0), np.full((8, 8), 100, np.int8)))
    state.ingest(PoseReport("d2", 1.0, 0.05, 0.05, 1.2, 0.0))
    planning = state.planning_grid().grid
    assert planning[0, 0] == 0                                  # within 0.3 m of where d2 flew
    assert planning[7, 7] == 100                                # 0.95 m away: a wall stays a wall


def test_stale_pose_does_not_overwrite_a_newer_one():
    state = fleet()
    state.ingest(PoseReport("R2", 5.0, 1.0, 1.0, 1.0, 0.0))
    state.ingest(PoseReport("R2", 3.0, 9.0, 9.0, 1.0, 0.0))
    assert state.poses["R2"].x == 1.0


def test_unknown_message_is_refused():
    with pytest.raises(TypeError, match="Unknown fleet message"):
        fleet().ingest(object())


def test_claim_board_must_belong_to_this_drone():
    grid = SharedGrid((2, 2), OccupancyGrid2DParams(0.1, 0.0, 0.0))
    with pytest.raises(ValueError, match="belongs to"):
        FleetState("R1", grid, ClaimBoard("R2"), DetectionBoard())


def test_capabilities_reject_impossible_values():
    with pytest.raises(ValueError, match="camera_hfov_rad"):
        Capabilities("E1", "evo", math.pi, 5.0, 1.2, 1.0, 0.25)
    with pytest.raises(ValueError, match="platform"):
        Capabilities("E1", "", 1.0, 5.0, 1.2, 1.0, 0.25)


def wide_fleet():
    grid = SharedGrid((60, 60), OccupancyGrid2DParams(0.1, 0.0, 0.0))
    return FleetState("R1", grid, ClaimBoard("R1"), DetectionBoard(merge_radius_m=1.0))


def test_our_flown_path_is_one_connected_line_of_cells():
    state = wide_fleet()
    for i in range(11):
        state.mark_flown(1.05 + 0.4 * i, 1.05)   # 0.4 m steps, four cells apart
    assert state.flown[10, 10:51].all() and state.flown.sum() == 41


def test_a_jump_in_our_pose_is_not_drawn_as_flight():
    state = wide_fleet()
    state.mark_flown(1.05, 1.05)
    state.mark_flown(4.05, 1.05)
    assert state.flown.sum() == 2
