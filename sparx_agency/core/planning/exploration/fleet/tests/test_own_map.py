import math

import numpy as np
import pytest

from sparx_agency.core.common.types import Intrinsics
from sparx_agency.core.planning.exploration.fleet import FREE, OCCUPIED, UNKNOWN
from sparx_agency.core.planning.exploration.fleet.own_map import BodyPose, FleetMapSettings, OwnMap, normalize_depth

# SJTU's front depth camera, scaled from 600x600 to 120x120 to keep the test fast.
SIDE = 120
INTRINSICS = Intrinsics(SIDE, SIDE, (SIDE / 2) / math.tan(1.3098 / 2), (SIDE / 2) / math.tan(1.3098 / 2),
                        SIDE / 2, SIDE / 2)
SETTINGS = FleetMapSettings(origin_xy=(-10.0, -10.0), size_m=40.0, resolution_m=0.1, stride=2)


def wall_ahead(distance_m):
    return np.full((SIDE, SIDE), distance_m, np.float32)


def cell(world, x, y):
    gx, gy = world.world_to_grid(x, y)
    return world.grid[gy, gx]


def test_a_wall_ahead_is_occupied_the_gap_free_and_behind_unknown():
    own = OwnMap("d1", SETTINGS)
    world = own.integrate(wall_ahead(3.0), BodyPose(5.0, 5.0, 1.2, 0.0), INTRINSICS, 0.1, 10.0)
    assert cell(world, 5.0 + 0.2 + 3.0 - 0.05, 5.0) == OCCUPIED   # the wall's cell, not the one past it
    assert cell(world, 6.5, 5.0) == FREE
    assert cell(world, 2.0, 5.0) == UNKNOWN


def test_every_drone_maps_into_the_same_frame_wherever_it_starts():
    first = OwnMap("d1", SETTINGS).integrate(wall_ahead(3.0), BodyPose(0.0, 0.0, 1.2, 0.0), INTRINSICS, 0.1, 10.0)
    second = OwnMap("d2", SETTINGS).integrate(wall_ahead(3.0), BodyPose(8.0, 4.0, 1.2, math.pi), INTRINSICS, 0.1, 10.0)
    assert (first.origin_x, first.origin_y) == (second.origin_x, second.origin_y) == SETTINGS.origin_xy
    assert first.grid.shape == second.grid.shape == SETTINGS.shape


def test_patches_carry_only_news_and_rebuild_the_map_in_a_shared_grid():
    own = OwnMap("d1", SETTINGS)
    assert own.patch(0.0) is None
    own.integrate(wall_ahead(3.0), BodyPose(5.0, 5.0, 1.2, 0.0), INTRINSICS, 0.1, 10.0)
    first = own.patch(1.0)
    assert first is not None and own.patch(1.5) is None
    world = own.integrate(wall_ahead(3.0), BodyPose(5.0, 5.0, 1.2, math.pi / 2), INTRINSICS, 0.1, 10.0)
    second = own.patch(2.0)
    assert second is not None and second.cells.size < world.grid.size
    shared = SETTINGS.empty_shared_grid()
    shared.apply(first)
    shared.apply(second)
    np.testing.assert_array_equal(shared.merged().grid, world.grid)


def test_near_the_box_edge_a_frame_is_skipped_not_fatal():
    own = OwnMap("d1", SETTINGS)
    inside = own.integrate(wall_ahead(3.0), BodyPose(5.0, 5.0, 1.2, 0.0), INTRINSICS, 0.1, 10.0)
    near_edge = own.integrate(wall_ahead(3.0), BodyPose(24.0, 5.0, 1.2, 0.0), INTRINSICS, 0.1, 10.0)
    assert near_edge is inside and own.frames_skipped_at_edge == 1


def test_a_first_frame_at_the_edge_still_raises_so_a_bad_box_is_caught():
    with pytest.raises(ValueError):
        OwnMap("d1", SETTINGS).integrate(wall_ahead(3.0), BodyPose(24.0, 5.0, 1.2, 0.0), INTRINSICS, 0.1, 10.0)


def test_normalize_depth_marks_clipped_ends():
    raw = np.array([[-np.inf, 0.05, 2.0, 10.0, np.inf, np.nan]], np.float32)
    out = normalize_depth(raw, 0.1, 10.0)
    assert np.isnan(out[0, 0]) and np.isnan(out[0, 1]) and np.isnan(out[0, 5])
    assert out[0, 2] == 2.0
    assert out[0, 3] == np.inf and out[0, 4] == np.inf
    assert raw[0, 2] == 2.0 and raw[0, 3] == 10.0, "input must not be modified"


def test_landed_or_underground_altitude_is_refused():
    with pytest.raises(ValueError, match="altitude"):
        OwnMap("d1", SETTINGS).integrate(wall_ahead(3.0), BodyPose(0, 0, 0.0, 0), INTRINSICS, 0.1, 10.0)


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        FleetMapSettings(origin_xy=(0, 0), size_m=0.0)
    with pytest.raises(ValueError):
        FleetMapSettings(origin_xy=(0, 0), size_m=10.0, stride=0)
