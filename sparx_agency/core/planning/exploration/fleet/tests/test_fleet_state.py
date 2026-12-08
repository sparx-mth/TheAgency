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
