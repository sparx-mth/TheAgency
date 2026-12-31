"""One SJTU drone running cooperative FALCON: odom + depth in, cmd_vel + fleet messages out.

  ros2 run is not used; the launcher runs:
  python -m sparx_agency.tasks.planning.falcon_fleet.falcon_fleet_node \
      --ros-args -p drone_id:=d1 -p config:=<yaml> -p sharing:=true -p run_dir:=<dir> -p use_sim_time:=true
A config with a `search` section also needs -p scan_dir:=<Voxel Mapper scan>, the geometry sightings are checked against.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Empty, Int8, String

from sparx_agency.core.planning.exploration.fleet.explorer import VelocityCommand
from sparx_agency.robots.SJTU.adapters.drone_topics import DroneTopics
from sparx_agency.tasks.planning.falcon_fleet import config as fleet_config
from sparx_agency.tasks.planning.falcon_fleet import ros_conversions as conv
from sparx_agency.tasks.planning.falcon_fleet.metrics import MetricsLog
from sparx_agency.tasks.planning.falcon_fleet.pose_history import PoseHistory

CONTROL_HZ = 10.0
METRICS_PERIOD_S = 2.0
MAP_PERIOD_S = 1.0
SNAPSHOT_PERIOD_S = 30.0
TAKEOFF_RETRY_S = 1.0


class FalconFleetNode(Node):

    def __init__(self):
        super().__init__("falcon_fleet")
        drone_id = self.declare_parameter("drone_id", "").value
        config_path = self.declare_parameter("config", "").value
        sharing = self.declare_parameter("sharing", True).value
        run_dir = self.declare_parameter("run_dir", "").value
        scan_dir = self.declare_parameter("scan_dir", "").value
        zones_file = self.declare_parameter("zones_file", "").value
        if not drone_id or not config_path or not run_dir:
            raise ValueError("drone_id, config and run_dir parameters are required")
        self.cfg = fleet_config.load(config_path)
        self.explorer = self.cfg.build_explorer(drone_id, sharing)
        self.topics = DroneTopics.for_namespace("/" + drone_id)
        self.run_dir = run_dir
        self.metrics = MetricsLog(os.path.join(run_dir, "drone_%s.jsonl" % drone_id))
        self.stuck_metrics = MetricsLog(os.path.join(run_dir, "stuck_%s.jsonl" % drone_id))
        self._stuck_written = 0
        self.body = None
        self.history = PoseHistory()
        self.intrinsics = None
        self.flight_state = None
        self.travel_m = 0.0
        self.last_command = VelocityCommand()
        self.depth_counts = {}
        self._last = {"depth": -math.inf, "takeoff": -math.inf, "metrics": -math.inf, "tick": None}
        self.sighting, self.landmarks = (None, None) if self.cfg.search is None else \
            self._gt_sightings(scan_dir, zones_file)
        self.landmark_metrics = MetricsLog(os.path.join(run_dir, "landmarks_%s.jsonl" % drone_id))
        self._found_written = False
        self._wire(drone_id)
        self.get_logger().info("%s exploring, sharing=%s" % (drone_id, sharing))

    def _gt_sightings(self, scan_dir: str, zones_file: str):
        """The target's sighting, and the landmarks the oracle prior watches for (None without a prior)."""
        from sparx_agency.robots.ROBOTICAN import scan_depth   # Sphera only; SJTU runs have no search
        from sparx_agency.tasks.planning.falcon_fleet.scan_sightings import LandmarkWatch, target_sighting
        from sparx_agency.tasks.planning.falcon_fleet.sphera_zones import load_zones
        if not scan_dir:
            raise ValueError("a search config needs the scan_dir parameter")
        scan = scan_depth.load_scan(scan_dir)
        sighting = target_sighting(scan, self.cfg, self.explorer.id)
        if not self.cfg.search.prior_labels:
            return sighting, None
        if not zones_file:
            raise ValueError("a search prior needs the zones_file parameter")
        landmarks = LandmarkWatch(scan, load_zones(zones_file), self.cfg, self.explorer.id)
        if not len(landmarks):
            raise ValueError("no zone object has a prior type %s" % (self.cfg.search.prior_labels,))
        return sighting, landmarks

    def _look_for_target(self, now: float) -> None:
        body, forward = self.body, self.cfg.map.camera_offset_forward_m
        camera = (body.x + forward * math.cos(body.yaw), body.y + forward * math.sin(body.yaw), body.z)
        if self.sighting.sees(camera, body.yaw):
            t = self.sighting.target
            self.explorer.report_detection(t.label, t.x, t.y, t.z, 1.0, now)
            self.get_logger().info("saw %s at (%.1f, %.1f) from (%.1f, %.1f)" % (t.label, t.x, t.y, body.x, body.y))
        if self.landmarks is None:
            return
        for landmark, t in self.landmarks.newly_seen(camera, body.yaw):
            self.explorer.report_detection(t.label, t.x, t.y, t.z, 1.0, now)
            self.landmark_metrics.write(t=round(now, 2), drone=self.explorer.id, name=landmark.name,
                                        type=landmark.type, at=[round(camera[0], 2), round(camera[1], 2)])

    def _write_found(self, now: float) -> None:
        """search_<id>.json: when this drone stopped and who saw the target; the launcher ends the run on all."""
        fused = self.explorer.state.detections.found(self.cfg.search.label, min_confidence=0.0)[0]
        with open(os.path.join(self.run_dir, "search_%s.json" % self.explorer.id), "w") as f:
            json.dump({"t": round(now, 2), "drone": self.explorer.id, "seen_by": sorted(fused.seen_by),
                       "at": [round(fused.x, 2), round(fused.y, 2)], "travel_m": round(self.travel_m, 2)}, f)
        self._found_written = True

    def _wire(self, drone_id: str) -> None:
        t = self.topics
        self.create_subscription(Odometry, t.odom, self._on_odom, qos_profile_sensor_data)
        self.create_subscription(Image, t.front_depth_image, self._on_depth, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, t.front_depth_camera_info, self._on_info, qos_profile_sensor_data)
        self.create_subscription(Int8, t.state, self._on_state, 10)
        self.create_subscription(String, "/fleet/in/" + drone_id, self._on_fleet, 100)
        self.cmd_pub = self.create_publisher(Twist, t.cmd_vel, 10)
        self.takeoff_pub = self.create_publisher(Empty, t.takeoff, 10)
        self.fleet_pub = self.create_publisher(String, "/fleet/out/" + drone_id, 100)
        self.map_pub = self.create_publisher(OccupancyGrid, t.namespace + "/fleet_map", 1)
        self.target_pub = self.create_publisher(PointStamped, t.namespace + "/fleet_target", 1)
        self.path_pub = self.create_publisher(Path, t.namespace + "/fleet_path", 1)
        self.create_timer(1.0 / CONTROL_HZ, self._tick)

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_odom(self, msg: Odometry) -> None:
        body = conv.odometry_to_body(msg)
        if self.body is not None:
            self.travel_m += math.hypot(body.x - self.body.x, body.y - self.body.y)
        self.body = body
        self.history.add(conv.stamp_seconds(msg.header), body)

    def _on_info(self, msg: CameraInfo) -> None:
        self.intrinsics = conv.camera_info_to_intrinsics(msg)

    def _on_state(self, msg: Int8) -> None:
        self.flight_state = int(msg.data)

    def _on_fleet(self, msg: String) -> None:
        self.explorer.receive(msg.data)

    def _on_depth(self, msg: Image) -> None:
        now = self._now()
        taken_at = self.history.at(conv.stamp_seconds(msg.header))
        reason = self._depth_rejection(taken_at, now)
        self.depth_counts[reason] = self.depth_counts.get(reason, 0) + 1
        if reason != "used":
            return
        self._last["depth"] = now
        depth = conv.depth_image_to_metres(msg)
        self.explorer.on_depth(depth, taken_at, self.intrinsics, self.cfg.depth.min_range_m,
                               self.cfg.depth.max_range_m)

    def _depth_rejection(self, taken_at, now: float) -> str:
        """Why a depth frame is not mapped, or "used"; counted so a silent map has a reason."""
        if self.intrinsics is None:
            return "no_camera_info"
        if self.flight_state != conv.FLYING:
            return "not_flying"
        if now - self._last["depth"] < 1.0 / self.cfg.depth.rate_hz:
            return "rate_limited"
        if taken_at is None:
            return "no_pose_at_stamp"   # older than the odometry history, or across a hole in it
        if taken_at.z <= 0.3:
            return "not_flying"
        return "used"

    def _tick(self) -> None:
        now = self._now()
        dt = 1.0 / CONTROL_HZ if self._last["tick"] is None else max(1e-3, now - self._last["tick"])
        self._last["tick"] = now
        command = VelocityCommand()
        if self.flight_state == conv.LANDED and now - self._last["takeoff"] >= TAKEOFF_RETRY_S:
            self._last["takeoff"] = now
            self.takeoff_pub.publish(Empty())
        elif self.flight_state == conv.FLYING and self.body is not None:
            if self.sighting is not None and not self.explorer.found:
                self._look_for_target(now)
            command, outgoing = self.explorer.tick(self.body, now, dt)
            for payload in outgoing:
                self.fleet_pub.publish(String(data=payload))
            for record in self.explorer.stuck_log[self._stuck_written:]:
                self.stuck_metrics.write(drone=self.explorer.id, **record)
            self._stuck_written = len(self.explorer.stuck_log)
        if self.explorer.found and not self._found_written:
            self._write_found(now)
        self.last_command = command
        twist = Twist()
        conv.fill_twist(twist, command)
        self.cmd_pub.publish(twist)   # SJTU holds the last command, so zero is sent explicitly
        if now - self._last["metrics"] >= METRICS_PERIOD_S:
            self._last["metrics"] = now
            self._record(now)
        if now - self._last.get("map", -math.inf) >= MAP_PERIOD_S:
            self._last["map"] = now
            self._publish_map()
        if now - self._last.get("snapshot", -math.inf) >= SNAPSHOT_PERIOD_S:
            self._last["snapshot"] = now
            self._snapshot_own_map(now)

    def _snapshot_own_map(self, now: float) -> None:
        """Own map every SNAPSHOT_PERIOD_S, so fleet coverage over time is the union across drones."""
        world = self.explorer.own_map.world
        if world is None:
            return
        directory = os.path.join(self.run_dir, "snapshots")
        os.makedirs(directory, exist_ok=True)
        np.savez_compressed(os.path.join(directory, "own_%s_%05d.npz" % (self.explorer.id, int(now))),
                            grid=np.asarray(world.grid, dtype=np.int8))

    def _publish_map(self) -> None:
        """The merged map, current target and its planned path, for RViz and the video recorder."""
        grid = OccupancyGrid()
        grid.header.stamp = self.get_clock().now().to_msg()
        conv.fill_occupancy_grid(grid, self.explorer.state.grid.merged())
        self.map_pub.publish(grid)
        target = self.explorer.target
        if target is not None:
            point = PointStamped()
            point.header = grid.header
            point.point.x, point.point.y = float(target.xy[0]), float(target.xy[1])
            self.target_pub.publish(point)
        path = Path()
        path.header = grid.header
        for x, y in (() if target is None else target.path):
            waypoint = PoseStamped()
            waypoint.header = grid.header
            waypoint.pose.position.x, waypoint.pose.position.y = float(x), float(y)
            path.poses.append(waypoint)
        self.path_pub.publish(path)

    def _record(self, now: float) -> None:
        e = self.explorer
        cell_m2 = self.cfg.map.resolution_m ** 2
        own = 0 if e.own_map.world is None else int(np.count_nonzero(e.own_map.world.grid != -1))
        merged = int(np.count_nonzero(e.state.grid.merged().grid != -1))
        body, c = self.body, self.last_command
        target = None if e.target is None else [round(e.target.xy[0], 2), round(e.target.xy[1], 2), e.target.source]
        planned_path = None if e.target is None else _rounded_points(e.target.path)
        followed_path = None if e.target is None else _rounded_points(e.follower.active_path)
        self.metrics.write(t=round(now, 2), drone=e.id, mode=e.mode, travel_m=round(self.travel_m, 2),
                           own_known_m2=own * cell_m2, merged_known_m2=merged * cell_m2,
                           pose=None if body is None else [round(body.x, 2), round(body.y, 2), round(body.z, 2), round(body.yaw, 3)],
                           target=target, planned_path=planned_path, followed_path=followed_path,
                           cmd=[round(v, 2) for v in (c.vx, c.vy, c.vz, c.wz)],
                           stuck_events=e.stuck_events, depth=dict(self.depth_counts),
                           peers=sorted(e.state.peers()),
                           flight_state=self.flight_state)


    def save_own_map(self) -> None:
        """The drone's own final grid, so a no-sharing run's fleet coverage can be the true union."""
        world = self.explorer.own_map.world
        if world is not None:
            np.save(os.path.join(self.run_dir, "own_map_%s.npy" % self.explorer.id), np.asarray(world.grid))


def _rounded_points(points) -> list:
    return [[round(x, 2), round(y, 2)] for x, y in points]


def main() -> None:
    rclpy.init()
    node = FalconFleetNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save_own_map()
        node.metrics.close()
        node.stuck_metrics.close()
        if rclpy.ok():   # on Ctrl-C rclpy has already shut its context, and a publish would raise
            node.cmd_pub.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
