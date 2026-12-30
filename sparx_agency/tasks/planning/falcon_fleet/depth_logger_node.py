"""Log every drone's depth with the pose at its stamp, decimated, for the offline voxel video.

  python -m sparx_agency.tasks.planning.falcon_fleet.depth_logger_node \
      --ros-args -p config:=<yaml> -p run_dir:=<dir> [-p period_s:=1.0 -p step:=4]

Writes <run_dir>/depth_<id>/chunk_NNN.npz every FLUSH_PERIOD_S, so a killed run keeps all but the tail.
"""
from __future__ import annotations

import os
from functools import partial

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from sparx_agency.robots.SJTU.adapters.drone_topics import DroneTopics
from sparx_agency.tasks.planning.falcon_fleet import config as fleet_config
from sparx_agency.tasks.planning.falcon_fleet import ros_conversions as conv
from sparx_agency.tasks.planning.falcon_fleet.pose_history import PoseHistory

FLUSH_PERIOD_S = 30.0


class DroneLog:

    def __init__(self, directory: str, step: int):
        os.makedirs(directory, exist_ok=True)
        self.directory = directory
        self.step = step
        self.history = PoseHistory()
        self.intrinsics = None
        self.last_kept_s = -np.inf
        self.chunks = 0
        self._clear()

    def _clear(self):
        self.t, self.poses, self.depths = [], [], []

    def flush(self) -> None:
        if not self.t:
            return
        k = self.intrinsics
        np.savez_compressed(os.path.join(self.directory, "chunk_%03d.npz" % self.chunks),
                            t=np.array(self.t), pose=np.array(self.poses),
                            depth=np.stack(self.depths), step=self.step,
                            fx_fy_cx_cy=np.array([k.fx, k.fy, k.cx, k.cy]))
        self.chunks += 1
        self._clear()


class DepthLoggerNode(Node):

    def __init__(self):
        super().__init__("fleet_depth_logger")
        cfg = fleet_config.load(self.declare_parameter("config", "").value)
        run_dir = self.declare_parameter("run_dir", "").value
        self.period_s = float(self.declare_parameter("period_s", 1.0).value)
        self.step = int(self.declare_parameter("step", 4).value)
        if not run_dir:
            raise ValueError("run_dir parameter is required")
        self.logs = {d: DroneLog(os.path.join(run_dir, "depth_%s" % d), self.step) for d in cfg.drones}
        for d in cfg.drones:
            t = DroneTopics.for_namespace("/" + d)
            self.create_subscription(Odometry, t.odom, partial(self._on_odom, d), qos_profile_sensor_data)
            self.create_subscription(CameraInfo, t.front_depth_camera_info, partial(self._on_info, d),
                                     qos_profile_sensor_data)
            self.create_subscription(Image, t.front_depth_image, partial(self._on_depth, d), qos_profile_sensor_data)
        self.create_timer(FLUSH_PERIOD_S, self.flush)
        self.get_logger().info("logging depth of %s every %.1f s, 1/%d resolution" % (
            ", ".join(cfg.drones), self.period_s, self.step))

    def _on_odom(self, drone, msg):
        self.logs[drone].history.add(conv.stamp_seconds(msg.header), conv.odometry_to_body(msg))

    def _on_info(self, drone, msg):
        self.logs[drone].intrinsics = conv.camera_info_to_intrinsics(msg)

    def _on_depth(self, drone, msg):
        log = self.logs[drone]
        stamp = conv.stamp_seconds(msg.header)
        body = log.history.at(stamp)
        if log.intrinsics is None or body is None or stamp - log.last_kept_s < self.period_s:
            return
        log.last_kept_s = stamp
        log.t.append(stamp)
        log.poses.append([body.x, body.y, body.z, body.yaw])
        log.depths.append(conv.depth_image_to_metres(msg)[::log.step, ::log.step].astype(np.float16))

    def flush(self):
        for log in self.logs.values():
            log.flush()


def main() -> None:
    rclpy.init()
    node = DepthLoggerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.flush()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
