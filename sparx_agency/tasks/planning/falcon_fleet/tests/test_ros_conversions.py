import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sparx_agency.core.planning.exploration.fleet.explorer import VelocityCommand
from sparx_agency.tasks.planning.falcon_fleet import ros_conversions as conv


def quaternion(yaw):
    return NS(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))


def test_odometry_gives_world_position_and_ccw_yaw():
    odom = NS(pose=NS(pose=NS(position=NS(x=1.0, y=-2.0, z=1.4), orientation=quaternion(2.5))))
    body = conv.odometry_to_body(odom)
    assert (body.x, body.y, body.z) == (1.0, -2.0, 1.4)
    assert body.yaw == pytest.approx(2.5)


def image(depth, step_pad=0, bigendian=False):
    h, w = depth.shape
    dtype = ">f4" if bigendian else "<f4"
    rows = [np.ascontiguousarray(r, dtype=dtype).tobytes() + b"\0" * step_pad for r in depth]
    return NS(encoding="32FC1", is_bigendian=bigendian, height=h, width=w, step=w * 4 + step_pad,
              data=b"".join(rows))


@pytest.mark.parametrize("pad,bigendian", [(0, False), (8, False), (0, True)])
def test_depth_image_decodes_with_row_padding_and_either_endianness(pad, bigendian):
    depth = np.array([[1.0, 2.5, np.inf], [0.3, np.nan, 9.9]], np.float32)
    out = conv.depth_image_to_metres(image(depth, pad, bigendian))
    np.testing.assert_array_equal(out, depth)
    assert out.dtype == np.float32 and out.flags.writeable


def test_millimetre_depth_is_refused():
    with pytest.raises(ValueError, match="32FC1"):
        conv.depth_image_to_metres(NS(encoding="16UC1"))


def test_camera_info_to_intrinsics_and_missing_focal_length():
    info = NS(width=600, height=600, k=[390.6, 0, 300, 0, 390.6, 300, 0, 0, 1])
    k = conv.camera_info_to_intrinsics(info)
    assert (k.width, k.fx, k.cy) == (600, 390.6, 300)
    with pytest.raises(ValueError, match="focal"):
        conv.camera_info_to_intrinsics(NS(width=600, height=600, k=[0.0] * 9))


def test_occupancy_grid_round_trips_with_its_frame():
    from sparx_agency.core.planning.environment import OccupancyGrid2D, OccupancyGrid2DParams
    grid = np.array([[-1, 0, 100], [0, 0, -1]], np.int8)
    world = OccupancyGrid2D(grid, OccupancyGrid2DParams(0.15, -19.0, -42.0))
    msg = NS(header=NS(frame_id=""), info=NS(resolution=0, height=0, width=0,
                                             origin=NS(position=NS(x=0, y=0), orientation=NS(w=0))), data=None)
    conv.fill_occupancy_grid(msg, world)
    assert (msg.info.width, msg.info.height, msg.info.origin.position.y) == (3, 2, -42.0)
    np.testing.assert_array_equal(conv.occupancy_grid_to_array(msg), grid)


def test_rgb_image_becomes_bgr_with_row_padding():
    rgb = np.array([[[255, 0, 0], [0, 255, 0]]], np.uint8)
    data = rgb.tobytes() + b"\0\0"
    out = conv.rgb_image_to_bgr(NS(encoding="rgb8", height=1, width=2, step=8, data=data))
    assert out[0, 0].tolist() == [0, 0, 255] and out[0, 1].tolist() == [0, 255, 0]
    with pytest.raises(ValueError):
        conv.rgb_image_to_bgr(NS(encoding="mono8"))


def test_fill_twist_leaves_roll_and_pitch_alone():
    twist = NS(linear=NS(x=9, y=9, z=9), angular=NS(x=9, y=9, z=9))
    conv.fill_twist(twist, VelocityCommand(0.3, -0.1, 0.2, 0.5))
    assert (twist.linear.x, twist.linear.y, twist.linear.z, twist.angular.z) == (0.3, -0.1, 0.2, 0.5)
    assert twist.angular.x == 0.0 and twist.angular.y == 0.0
