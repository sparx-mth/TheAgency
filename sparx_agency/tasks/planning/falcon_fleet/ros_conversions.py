"""ROS message fields to core types and back, without importing rclpy.

Every function takes a duck-typed message, so it is tested with plain objects
and the node stays a thin wrapper.
"""
from __future__ import annotations

import math

import numpy as np

from sparx_agency.core.common.types import Intrinsics
from sparx_agency.core.planning.exploration.fleet.explorer import VelocityCommand
from sparx_agency.core.planning.exploration.fleet.own_map import BodyPose

# /<ns>/state, std_msgs/Int8: plugin_drone_private.h LANDED_MODEL .. LANDING_MODEL
LANDED, FLYING, TAKINGOFF, LANDING = 0, 1, 2, 3


def yaw_from_quaternion(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def odometry_to_body(odometry) -> BodyPose:
    """SJTU /<ns>/odom is ground truth in <ns>/odom, which is identical to world."""
    p = odometry.pose.pose.position
    return BodyPose(p.x, p.y, p.z, yaw_from_quaternion(odometry.pose.pose.orientation))


def stamp_seconds(header) -> float:
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def depth_image_to_metres(image) -> np.ndarray:
    """sensor_msgs/Image 32FC1 (SJTU's encoding) to an HxW float32 array, copied."""
    if image.encoding != "32FC1":
        raise ValueError("expected 32FC1 depth in metres, got %r" % image.encoding)
    dtype = np.dtype(">f4" if image.is_bigendian else "<f4")
    rows = np.frombuffer(bytes(image.data), dtype=np.uint8).reshape(image.height, image.step)
    return rows[:, :image.width * 4].copy().view(dtype).reshape(image.height, image.width).astype(np.float32)


def camera_info_to_intrinsics(info) -> Intrinsics:
    k = info.k
    if k[0] <= 0 or k[4] <= 0:
        raise ValueError("camera_info has no focal length: k=%r" % (list(k),))
    return Intrinsics(int(info.width), int(info.height), float(k[0]), float(k[4]), float(k[2]), float(k[5]))


def fill_twist(twist, command: VelocityCommand) -> None:
    """Flight fields only: angular.x/y mean roll/pitch on SJTU while not flying."""
    twist.linear.x, twist.linear.y, twist.linear.z = command.vx, command.vy, command.vz
    twist.angular.x = twist.angular.y = 0.0
    twist.angular.z = command.wz
