"""Record a run as fleet.mp4 (the drones' union map with trails, planned paths and targets) and views.mp4 (every camera).

  python -m sparx_agency.tasks.planning.falcon_fleet.fleet_recorder_node \
      --ros-args -p config:=<yaml> -p run_dir:=<dir> -p title:="sharing on" -p use_sim_time:=true

Frames are taken at FRAME_HZ of sim time and played at PLAYBACK_FPS, so the video runs faster than life.
"""
from __future__ import annotations

import math
import os
from functools import partial

import cv2
import rclpy
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from sparx_agency.core.planning.environment import OccupancyGrid2DParams
from sparx_agency.core.planning.exploration.fleet.grid_merge import SharedGrid
from sparx_agency.tasks.planning.falcon_fleet import config as fleet_config
from sparx_agency.tasks.planning.falcon_fleet import ros_conversions as conv
from sparx_agency.tasks.planning.falcon_fleet.video_frame import (
    FRAME_H, WIDTH, DroneView, MapFrame, compose_frame, compose_views_frame, views_frame_height)

FRAME_HZ = 2.0
PLAYBACK_FPS = 10
TRAIL_STEP_M = 0.1


class FleetRecorderNode(Node):

    def __init__(self):
        super().__init__("fleet_recorder")
        cfg = fleet_config.load(self.declare_parameter("config", "").value)
        run_dir = self.declare_parameter("run_dir", "").value
        self.title = self.declare_parameter("title", "").value
        self.side_camera = self.declare_parameter("side_camera", True).value   # the Rooster has none
        if not run_dir:
            raise ValueError("run_dir parameter is required")
        self.views = {d: DroneView(d) for d in cfg.drones}
        self.maps = {}
        self.map_params = None
        self.writer = _video(os.path.join(run_dir, "fleet.mp4"), FRAME_H)
        self.views_writer = _video(os.path.join(run_dir, "views.mp4"),
                                   views_frame_height(len(self.views), self.side_camera))
        self.frame_times = open(os.path.join(run_dir, "frame_times.txt"), "w")   # sim s per video frame, for clips
        for d in cfg.drones:
            ns = "/" + d
            self.create_subscription(Odometry, ns + "/odom", partial(self._on_odom, d), qos_profile_sensor_data)
            self.create_subscription(Image, ns + "/front/image_raw", partial(self._on_image, d, "front"),
                                     qos_profile_sensor_data)
            self.create_subscription(Image, ns + "/side/image_raw", partial(self._on_image, d, "side"),
                                     qos_profile_sensor_data)
            self.create_subscription(OccupancyGrid, ns + "/fleet_map", partial(self._on_map, d), 1)
            self.create_subscription(PointStamped, ns + "/fleet_target", partial(self._on_target, d), 1)
            self.create_subscription(Path, ns + "/fleet_path", partial(self._on_path, d), 1)
        self.create_timer(1.0 / FRAME_HZ, self._frame)
        self.frames = 0

    def _on_odom(self, drone, msg):
        body = conv.odometry_to_body(msg)
        view = self.views[drone]
        view.pose = (body.x, body.y, body.yaw)
        if not view.trail or math.dist(view.trail[-1], (body.x, body.y)) >= TRAIL_STEP_M:
            view.trail.append((body.x, body.y))

    def _on_image(self, drone, slot, msg):
        setattr(self.views[drone], slot, conv.rgb_image_to_bgr(msg))

    def _on_target(self, drone, msg):
        self.views[drone].target = (msg.point.x, msg.point.y)

    def _on_path(self, drone, msg):
        self.views[drone].path = tuple((p.pose.position.x, p.pose.position.y) for p in msg.poses)

    def _on_map(self, drone, msg):
        self.maps[drone] = conv.occupancy_grid_to_array(msg)
        self.map_params = OccupancyGrid2DParams(msg.info.resolution, msg.info.origin.position.x,
                                                msg.info.origin.position.y, "world")

    def _fleet_map(self):
        """Every drone's merged map voted together: with sharing off this is the union of own maps."""
        if not self.maps:
            return None
        first = next(iter(self.maps.values()))
        union = SharedGrid(first.shape, self.map_params)
        for drone, grid in self.maps.items():
            union.replace_layer(drone, grid)
        p = self.map_params
        return MapFrame(union.merged().grid, (p.origin_x, p.origin_y), p.resolution)

    def _frame(self):
        t = self.get_clock().now().nanoseconds * 1e-9
        views = list(self.views.values())
        self.writer.write(compose_frame(self._fleet_map(), views, t, self.title))
        self.views_writer.write(compose_views_frame(views, t, self.title, self.side_camera))
        self.frame_times.write("%.2f\n" % t)
        self.frame_times.flush()
        self.frames += 1


def _video(path: str, height: int) -> cv2.VideoWriter:
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), PLAYBACK_FPS, (WIDTH, height))
    if not writer.isOpened():
        raise RuntimeError("could not open %s for writing" % path)
    return writer


def main() -> None:
    rclpy.init()
    node = FleetRecorderNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.writer.release()   # without this the MP4 has no index and will not play
        node.views_writer.release()
        node.frame_times.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
