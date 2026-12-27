#!/usr/bin/env python3
"""Depth for one Sphera Rooster from a Voxel Mapper scan, in place of the DA3 depth processor.

  /<id>/localization (PoseStamped, GT bridge frame) -> /<id>/da3_depth (Image 32FC1, z-depth m, +inf = no hit)
The shim takes it from there as it takes DA3's, so a run differs from a DA3 run in the depth alone.

  python3 -m sparx_agency.robots.ROBOTICAN.adapters.rooster_scan_depth_node --ros-args -p rooster_id:=R1 \
    -p scan_dir:=/home/user1/SpheraAssets/mapping/map_2026-12-21_14-50-52 \
    -p calib_yaml:=sparx_agency/robots/ROBOTICAN/config/camera_rooster_sphera_fleet_540_360.yaml
"""
from __future__ import annotations

import math

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from sparx_agency.robots.ROBOTICAN.fleet_shim import pinhole_from_calib
from sparx_agency.robots.ROBOTICAN.scan_depth import camera_in_scan, load_scan, render_depth


def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class RoosterScanDepth(Node):
    def __init__(self):
        super().__init__("rooster_scan_depth")
        self.id = self.declare_parameter("rooster_id", "R1").value
        scan_dir = self.declare_parameter("scan_dir", "").value
        calib_yaml = self.declare_parameter("calib_yaml", "").value
        rate_hz = float(self.declare_parameter("rate_hz", 5.0).value)
        self.camera_above_origin_m = float(self.declare_parameter("camera_above_origin_m", 0.24).value)
        # Must match the fleet map's camera_offset_forward_m: 0 put every wall 0.2 m too far (run 20261221_150538).
        self.camera_forward_m = float(self.declare_parameter("camera_offset_forward_m", 0.2).value)
        self.max_range_m = float(self.declare_parameter("max_range_m", 10.0).value)
        if not scan_dir or not calib_yaml:
            raise ValueError("scan_dir and calib_yaml are required")
        with open(calib_yaml) as f:
            self.cam = pinhole_from_calib(yaml.safe_load(f))
        self.scan = load_scan(scan_dir)
        self.pose = None
        ns = "/" + self.id
        self.create_subscription(PoseStamped, ns + "/localization", self._on_pose, qos_profile_sensor_data)
        self.depth_pub = self.create_publisher(Image, ns + "/da3_depth", qos_profile_sensor_data)
        self.create_timer(1.0 / rate_hz, self._render)
        self.get_logger().info("scan depth for %s from %s, %s voxels" % (self.id, scan_dir, self.scan.occupied.shape))

    def _on_pose(self, msg: PoseStamped) -> None:
        self.pose = msg

    def _render(self) -> None:
        if self.pose is None:
            return
        p = self.pose.pose
        x, y, z, yaw = camera_in_scan(p.position.x, p.position.y, p.position.z + self.camera_above_origin_m,
                                      yaw_of(p.orientation), self.camera_forward_m)
        depth = render_depth(self.scan, self.cam, (x, y, z), yaw, self.max_range_m)
        image = Image(header=self.pose.header, height=self.cam.height, width=self.cam.width, encoding="32FC1",
                      is_bigendian=0, step=self.cam.width * 4, data=depth.tobytes())
        image.header.frame_id = self.id + "/front_camera"
        self.depth_pub.publish(image)


def main() -> None:
    rclpy.init()
    node = RoosterScanDepth()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
