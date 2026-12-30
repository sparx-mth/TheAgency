import math

import numpy as np
import pytest

from sparx_agency.core.planning.exploration.fleet.own_map import BodyPose
from sparx_agency.tasks.planning.falcon_fleet.voxel_map import DepthCamera, VoxelMap, depth_to_world

CAMERA = DepthCamera(fx=100.0, fy=100.0, cx=50.0, cy=40.0, forward_offset_m=0.2)


def single_pixel(row, col, metres, shape=(80, 100)):
    depth = np.full(shape, np.nan, np.float32)
    depth[row, col] = metres
    return depth


def test_centre_pixel_lands_straight_ahead_at_camera_height():
    point = depth_to_world(single_pixel(40, 50, 3.0), BodyPose(1.0, 2.0, 1.5, 0.0), CAMERA, 10.0)
    np.testing.assert_allclose(point, [[1.0 + 3.2, 2.0, 1.5]])


def test_yaw_rotates_ahead_and_right_pixels_go_to_the_drones_right():
    body = BodyPose(0.0, 0.0, 1.0, math.pi / 2)
    ahead = depth_to_world(single_pixel(40, 50, 2.0), body, CAMERA, 10.0)
    right = depth_to_world(single_pixel(40, 100 - 1, 2.0), body, CAMERA, 10.0)
    np.testing.assert_allclose(ahead, [[0.0, 2.2, 1.0]], atol=1e-9)
    assert right[0, 0] > 0.5   # facing +y, the drone's right is +x


def test_lower_pixels_are_lower_in_the_world():
    point = depth_to_world(single_pixel(80 - 1, 50, 2.0), BodyPose(0, 0, 1.5, 0), CAMERA, 10.0)
    assert point[0, 2] == pytest.approx(1.5 - (79 - 40) / 100.0 * 2.0)


def test_out_of_range_and_invalid_depth_are_dropped():
    depth = np.array([[np.nan, np.inf, -1.0, 0.0, 11.0, 5.0]], np.float32)
    assert depth_to_world(depth, BodyPose(0, 0, 1, 0), CAMERA, 10.0).shape == (1, 3)


def test_decimated_camera_matches_the_full_one():
    full = depth_to_world(single_pixel(60, 80, 4.0, (80, 100)), BodyPose(0, 0, 1, 0), CAMERA, 10.0)
    small = depth_to_world(single_pixel(15, 20, 4.0, (20, 25)), BodyPose(0, 0, 1, 0), CAMERA.decimated(4), 10.0)
    np.testing.assert_allclose(small, full)


def test_voxel_is_confirmed_on_its_second_hit_with_that_time_and_drone():
    voxels = VoxelMap(resolution_m=0.5, min_hits=2)
    voxels.add(np.array([[0.1, 0.1, 0.1]]), drone_index=0, t_s=1.0)
    assert voxels.confirmed()[0].shape == (0, 3)
    voxels.add(np.array([[0.2, 0.3, 0.4]]), drone_index=2, t_s=5.0)
    voxels.add(np.array([[0.4, 0.4, 0.4]]), drone_index=1, t_s=9.0)
    centres, first, drone = voxels.confirmed()
    np.testing.assert_allclose(centres, [[0.25, 0.25, 0.25]])
    assert first.tolist() == [5.0] and drone.tolist() == [2]


def test_many_points_in_one_voxel_in_one_frame_count_once():
    voxels = VoxelMap(resolution_m=1.0, min_hits=2)
    voxels.add(np.full((10, 3), 0.5), drone_index=0, t_s=0.0)
    assert len(voxels.confirmed()[1]) == 0


def test_the_chase_camera_keeps_its_drone_centred_and_sees_ahead_not_behind():
    from sparx_agency.tasks.planning.falcon_fleet.voxel_video import HEIGHT, WIDTH, ChaseCamera
    drone = np.array([10.0, 5.0, 1.4])
    camera = ChaseCamera(drone, math.pi / 2)
    u, v, depth = camera.project(np.array([drone, drone + [0.0, 8.0, 0.0], drone - [0.0, 12.0, 0.0]]))
    assert abs(u[0] - WIDTH // 2) <= 1 and 0 <= v[0] < HEIGHT and depth[0] > 0
    assert abs(u[1] - WIDTH // 2) <= 1 and v[1] < v[0] and depth[1] > depth[0]
    assert depth[2] < 0
