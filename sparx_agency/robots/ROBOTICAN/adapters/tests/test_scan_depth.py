import math

import numpy as np
import pytest

from sparx_agency.core.common.types import Intrinsics
from sparx_agency.core.planning.exploration.fleet import OCCUPIED
from sparx_agency.core.planning.exploration.fleet.own_map import BodyPose, FleetMapSettings, OwnMap
from sparx_agency.robots.ROBOTICAN.fleet_shim import Pinhole
from sparx_agency.robots.ROBOTICAN.scan_depth import (
    bridge_to_scan, camera_in_scan, from_occupancy, render_depth, segment_clear)

VOXEL = 0.1
CAM = Pinhole(54, 36, 11.18, 13.25, 26.5, 17.5)


def room(wall_x_m=3.0):
    """A floor slab at z 0-0.1 m and a wall across x = wall_x_m; 10 x 10 x 4 m from the origin."""
    occupied = np.zeros((40, 100, 100), bool)
    occupied[0] = True
    occupied[:, :, int(wall_x_m / VOXEL)] = True
    return from_occupancy(occupied, (0.0, 0.0, 0.0), VOXEL)


def test_the_wall_ahead_is_at_its_distance():
    depth = render_depth(room(), CAM, (1.0, 5.0, 1.4), 0.0, 10.0)
    assert depth[17, 26] == pytest.approx(2.0, abs=VOXEL)


def test_the_floor_below_the_horizon_is_where_the_camera_height_puts_it():
    depth = render_depth(room(wall_x_m=9.5), CAM, (1.0, 5.0, 1.4), 0.0, 10.0)
    row = 30
    expected = (1.4 - VOXEL) * CAM.fy / (row - CAM.cy)   # the slab's top is one voxel up
    assert depth[row, 26] == pytest.approx(expected, rel=0.08)


def test_looking_away_from_the_wall_sees_nothing_above_the_horizon():
    depth = render_depth(room(), CAM, (1.0, 5.0, 1.4), math.pi, 10.0)
    assert np.isinf(depth[5, 26])


def test_a_wall_beyond_range_is_not_seen():
    depth = render_depth(room(wall_x_m=8.0), CAM, (1.0, 5.0, 1.4), 0.0, 4.0)
    assert np.isinf(depth[17, 26])


def test_the_bridge_frame_is_the_state_frame_turned_half_a_turn():
    x, y, z, yaw = bridge_to_scan(1.0, -2.0, 1.4, 0.0)
    assert (x, y, z) == (-1.0, 2.0, 1.4) and yaw == pytest.approx(math.pi)


def test_a_wall_rendered_from_the_scan_maps_where_it_really_is():
    occupied = np.zeros((40, 200, 200), bool)   # state frame from (-10, -10, 0); the wall at state x = -3
    occupied[0] = True
    occupied[:, :, 70] = True
    scan = from_occupancy(occupied, (-10.0, -10.0, 0.0), VOXEL)
    settings = FleetMapSettings(origin_xy=(-10.0, -10.0), size_m=20.0, resolution_m=0.1, stride=1)
    body = BodyPose(1.0, 0.0, 1.4, 0.0)          # bridge frame: the wall's face is 1.9 m ahead, at x = 2.9
    x, y, z, yaw = camera_in_scan(body.x, body.y, body.z, body.yaw, settings.camera_offset_forward_m)
    depth = render_depth(scan, CAM, (x, y, z), yaw, 4.0)
    intrinsics = Intrinsics(CAM.width, CAM.height, CAM.fx, CAM.fy, CAM.cx, CAM.cy)
    world = OwnMap("R1", settings).integrate(depth, body, intrinsics, 0.1, 4.0)
    row = world.grid[world.world_to_grid(0.0, 0.0)[1]]
    first_wall_x = world.origin_x + (np.argmax(row == OCCUPIED) + 0.5) * world.resolution
    assert first_wall_x == pytest.approx(2.9, abs=0.15)


def test_a_segment_through_a_wall_is_blocked_and_one_beside_it_is_clear():
    scan = room(wall_x_m=3.0)
    assert not segment_clear(scan, (1.0, 5.0, 1.4), (5.0, 5.0, 0.5), 0.2)
    assert segment_clear(scan, (1.0, 5.0, 1.4), (2.5, 5.0, 0.5), 0.2)


def test_an_object_against_the_wall_is_still_visible_from_its_side():
    assert segment_clear(room(wall_x_m=3.0), (1.0, 5.0, 1.4), (2.95, 5.0, 0.5), 0.2)


def test_an_object_on_the_floor_is_not_hidden_by_the_floor_under_it():
    assert segment_clear(room(wall_x_m=9.5), (1.0, 5.0, 1.4), (5.0, 5.0, 0.15), 0.2)
