#!/usr/bin/env python3
"""One Sphera Rooster presented as an SJTU drone, so falcon_fleet_node runs on it unchanged.

  /<id>/localization (PoseStamped, ground truth)   -> /<id>/odom (Odometry); x, y, yaw from GT, z = camera
  /<id>/fcu/ranger (Range, down)                     height above the surface below (the fleet map puts the
                                                     camera at z). The command unit holds the ranger, so over
                                                     a raised walkway that surface is the floor that matters.
  /<id>/rooster_status + height                      -> /<id>/state (Int8, SJTU LANDED/FLYING)
  /<id>/takeoff (Empty)                              -> cmd_nav arm, then takeoff
  /<id>/cmd_vel (Twist, body frame, REP 103)         -> control:=stick: cmd_nav move at COMMAND_HZ; zero once stale
                                                     control:=velocity: once airborne, cmd_nav release_sticks, then
                                                     /<id>/fcu/command/body/velocity at COMMAND_HZ, up speed from
                                                     the ranger toward hold_ranger_m; /<id>/fcu/set_offboard true
                                                     once they stream, false again on any cmd_nav land

  /<id>/da3_depth (DA3 depth processor)              -> /<id>/front_depth/depth/image_raw with the floor snapped
                                                     flat at the GT height, + camera_info from calib_yaml
With control:=stick altitude is the command unit's job (hover_z and its ranger hold).

  python3 -m sparx_agency.robots.ROBOTICAN.adapters.rooster_fleet_shim_node --ros-args -p rooster_id:=R1 \
    -p calib_yaml:=sparx_agency/robots/ROBOTICAN/config/camera_rooster_sphera_fleet_540_360.yaml
"""
from __future__ import annotations

import json
import math

import cv2
import rclpy
import numpy as np
import yaml
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Range
from std_msgs.msg import Empty, Int8, String
from std_srvs.srv import SetBool
from fcu_driver_interfaces.msg import BodyVelocityCommand

from sparx_agency.robots.ROBOTICAN.fleet_shim import (
    FLYING, AxisResponse, climb_rate, flight_state, is_stale, move_command, pinhole_from_calib, snap_floor,
    twist_to_axes)

COMMAND_HZ = 10.0
STATE_HZ = 5.0
TWIST_TIMEOUT_S = 0.5
RANGER_TIMEOUT_S = 1.0   # it publishes at 5 Hz
CAMERA_HEIGHT_RANGE_M = (0.8, 2.2)   # the ranger jumps to 0.2 m over rails and 10 m over drops
ARM_TO_TAKEOFF_S = 2.0
VIDEO_PERIOD_S = 0.5
TAKEOFF_COOLDOWN_S = 15.0   # falcon_fleet_node re-asks every second until /state says flying
CLIMB_GAIN_PER_S = 0.8
OFFBOARD_AFTER_SETPOINTS = 10   # PX4 refuses offboard until setpoints stream; 1 s of them
OFFBOARD_RETRY_S = 2.0
CLIMB_LIMIT_MPS = 0.3   # the ranger jumps over rails and drops; a jump moves the drone slowly, not at once


class RoosterFleetShim(Node):

    def __init__(self):
        super().__init__("rooster_fleet_shim")
        self.id = self.declare_parameter("rooster_id", "R1").value
        self.response = AxisResponse()
        self.camera_above_origin_m = float(self.declare_parameter("camera_above_origin_m", 0.24).value)
        self.floor_margin_m = float(self.declare_parameter("floor_margin_m", 0.45).value)
        self.ranger_at_rest_m = float(self.declare_parameter("ranger_at_rest_m", 0.13).value)   # landing logs, 19.12
        self.video_width = int(self.declare_parameter("video_width", 0).value)   # 0: no /front/image_raw
        self.control = self.declare_parameter("control", "stick").value
        if self.control not in ("stick", "velocity"):
            raise ValueError("control must be stick or velocity, got %r" % self.control)
        self.hold_ranger_m = float(self.declare_parameter("hold_ranger_m", 1.3).value)
        self.sticks_released = False
        self.setpoints_sent = 0
        self.offboard = False
        self.offboard_asked_s = None
        self.landing = False   # from a land until the next takeoff: the command unit's sticks own the drone
        calib_yaml = self.declare_parameter("calib_yaml", "").value
        with open(calib_yaml) as f:
            self.pinhole = pinhole_from_calib(yaml.safe_load(f))
        ns = "/" + self.id
        self.odom_pub = self.create_publisher(Odometry, ns + "/odom", 10)
        self.state_pub = self.create_publisher(Int8, ns + "/state", 10)
        self.cmd_nav_pub = self.create_publisher(String, ns + "/cmd_nav", 10)
        self.velocity_pub = self.create_publisher(BodyVelocityCommand, ns + "/fcu/command/body/velocity", 10)
        self.offboard_client = self.create_client(SetBool, ns + "/fcu/set_offboard")
        self.create_subscription(String, ns + "/cmd_nav", self._on_cmd_nav, 10)
        self.create_subscription(PoseStamped, ns + "/localization", self._on_pose, 10)
        self.create_subscription(String, ns + "/rooster_status", self._on_status, 10)
        self.create_subscription(Empty, ns + "/takeoff", self._on_takeoff, 10)
        self.create_subscription(Twist, ns + "/cmd_vel", self._on_twist, 10)
        self.create_subscription(Range, ns + "/fcu/ranger", self._on_ranger, qos_profile_sensor_data)
        self.info_pub = self.create_publisher(CameraInfo, ns + "/front_depth/depth/camera_info", qos_profile_sensor_data)
        self.depth_pub = self.create_publisher(Image, ns + "/front_depth/depth/image_raw", qos_profile_sensor_data)
        self.create_subscription(Image, ns + "/da3_depth", self._on_depth, qos_profile_sensor_data)
        if self.video_width > 0:
            self.rgb_pub = self.create_publisher(Image, ns + "/front/image_raw", qos_profile_sensor_data)
            self.create_subscription(String, ns + "/rgb_frame_path", self._on_rgb_path, 10)
        self.rgb_sent_s = -math.inf
        self.create_timer(1.0 / COMMAND_HZ, self._send_move)
        self.create_timer(1.0 / STATE_HZ, self._send_state)
        self.z = None
        self.floor_z = None
        self.ranger_m = None
        self.ranger_s = None
        self.status = None
        self.twist = None
        self.twist_s = None
        self.r_axis = 0.0
        self.takeoff_asked_s = None
        self.arm_timer = None
        self.get_logger().info("rooster_fleet_shim ready for %s" % self.id)

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_pose(self, msg: PoseStamped) -> None:
        odom = Odometry()
        odom.header = msg.header
        odom.header.frame_id = "world"
        odom.child_frame_id = self.id + "/base_link"
        odom.pose.pose = msg.pose
        if self.floor_z is None or flight_state(self.status, self.z) != FLYING and self.takeoff_asked_s is None:
            self.floor_z = msg.pose.position.z   # Sphera levels differ (rooster-indoor-3: z 0 and 12); the map wants z=0
        self.z = msg.pose.position.z - self.floor_z
        odom.pose.pose.position.z = self._camera_height()
        self.odom_pub.publish(odom)

    def _on_ranger(self, msg: Range) -> None:
        if math.isfinite(msg.range):
            self.ranger_m = msg.range
            self.ranger_s = self._now()

    def _camera_height(self) -> float:
        """Above the surface below; the take-off floor when the ranger is silent."""
        if is_stale(self.ranger_s, self._now(), RANGER_TIMEOUT_S):
            return self.z + self.camera_above_origin_m
        height = self.ranger_m - self.ranger_at_rest_m + self.camera_above_origin_m
        return min(max(height, CAMERA_HEIGHT_RANGE_M[0]), CAMERA_HEIGHT_RANGE_M[1])

    def _on_rgb_path(self, msg: String) -> None:
        """Republish a small copy of the frame file ("{path} {sec} {nanosec}") for the run video."""
        path, sec, nanosec = msg.data.rsplit(" ", 2)
        if self._now() - self.rgb_sent_s < VIDEO_PERIOD_S:
            return
        frame = cv2.imread(path)
        if frame is None:
            return
        self.rgb_sent_s = self._now()
        height = int(round(frame.shape[0] * self.video_width / frame.shape[1]))
        small = cv2.resize(frame, (self.video_width, height), interpolation=cv2.INTER_AREA)
        image = Image(height=height, width=self.video_width, encoding="bgr8", is_bigendian=0,
                      step=self.video_width * 3, data=small.tobytes())
        image.header.stamp.sec, image.header.stamp.nanosec = int(sec), int(nanosec)
        image.header.frame_id = self.id + "/front_camera"
        self.rgb_pub.publish(image)

    def _on_depth(self, msg: Image) -> None:
        if msg.encoding != "32FC1" or self.z is None:
            return
        cam = self.pinhole.resized(msg.width, msg.height)
        depth = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width)
        snapped = snap_floor(depth, cam, self._camera_height(), self.floor_margin_m)
        out = Image(header=msg.header, height=msg.height, width=msg.width, encoding="32FC1",
                    is_bigendian=0, step=msg.width * 4, data=snapped.tobytes())
        self.depth_pub.publish(out)
        info = CameraInfo(header=msg.header, width=msg.width, height=msg.height, distortion_model="plumb_bob")
        info.d = [0.0] * 5
        info.k = [cam.fx, 0.0, cam.cx, 0.0, cam.fy, cam.cy, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [cam.fx, 0.0, cam.cx, 0.0, 0.0, cam.fy, cam.cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        self.info_pub.publish(info)

    def _on_status(self, msg: String) -> None:
        self.status = msg.data

    def _on_takeoff(self, _msg: Empty) -> None:
        if flight_state(self.status, self.z) == FLYING or not is_stale(self.takeoff_asked_s, self._now(),
                                                                         TAKEOFF_COOLDOWN_S):
            return
        self.takeoff_asked_s = self._now()
        self._cmd_nav({"action": "arm"})
        self.arm_timer = self.create_timer(ARM_TO_TAKEOFF_S, self._takeoff_after_arming)

    def _takeoff_after_arming(self) -> None:
        self.arm_timer.cancel()
        self._cmd_nav({"action": "takeoff"})

    def _on_twist(self, msg: Twist) -> None:
        self.twist = msg
        self.twist_s = self._now()

    def _send_move(self) -> None:
        if flight_state(self.status, self.z) != FLYING:
            return
        if is_stale(self.twist_s, self._now(), TWIST_TIMEOUT_S):
            vx = vy = wz = 0.0
        else:
            vx, vy, wz = self.twist.linear.x, self.twist.linear.y, self.twist.angular.z
        if self.control == "velocity":
            self._send_velocity(vx, vy, wz)
            return
        axes = twist_to_axes(vx, vy, wz, self.response, self.r_axis, 1.0 / COMMAND_HZ)
        self.r_axis = axes["r"]
        self.cmd_nav_pub.publish(String(data=move_command(axes)))

    def _send_velocity(self, vx: float, vy: float, wz: float) -> None:
        if self.landing:
            return
        if not self.sticks_released:
            if json.loads(self.status).get("busy_action"):
                return   # the takeoff climb still owns the throttle
            self._cmd_nav({"action": "release_sticks"})
            self.sticks_released = True
        ranger = None if is_stale(self.ranger_s, self._now(), RANGER_TIMEOUT_S) else self.ranger_m
        msg = BodyVelocityCommand()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.velocity.x, msg.velocity.y = vx, vy   # forward, left: REP 103 already
        msg.velocity.z = climb_rate(ranger, self.hold_ranger_m, CLIMB_GAIN_PER_S, CLIMB_LIMIT_MPS)
        msg.yaw_rate = wz   # CCW positive, as angular.z
        self.velocity_pub.publish(msg)
        self.setpoints_sent += 1
        if (not self.offboard and self.setpoints_sent >= OFFBOARD_AFTER_SETPOINTS
                and is_stale(self.offboard_asked_s, self._now(), OFFBOARD_RETRY_S)):
            self.offboard_asked_s = self._now()
            self._set_offboard(True)

    def _set_offboard(self, on: bool) -> None:
        future = self.offboard_client.call_async(SetBool.Request(data=on))
        future.add_done_callback(lambda done: self._offboard_answer(on, done.result()))

    def _offboard_answer(self, on: bool, response) -> None:
        self.get_logger().info("set_offboard %s -> %s %s" % (on, response.success, response.message))
        if on and response.success:
            self.offboard = True

    def _on_cmd_nav(self, msg: String) -> None:
        """Hand the throttle back before the command unit lands on it; offboard ignores the sticks.
        The status lags by up to 0.2 s, so it cannot tell us a land has begun (run 20261221_105931)."""
        action = json.loads(msg.data).get("action")
        if action == "takeoff":
            self.landing = False
            # A takeoff re-requests position mode, which drops PX4 out of offboard (run 20261223_152051: R1 bobbed on sticks).
            self._restart_handover()
        if self.control == "velocity" and action == "land":
            self.landing = True
            self._restart_handover()
            self._set_offboard(False)

    def _restart_handover(self) -> None:
        """Release the sticks and ask for offboard again once the command unit is done with the throttle."""
        self.sticks_released = False
        self.offboard = False
        self.setpoints_sent = 0

    def _send_state(self) -> None:
        self.state_pub.publish(Int8(data=flight_state(self.status, self.z)))

    def _cmd_nav(self, command: dict) -> None:
        self.cmd_nav_pub.publish(String(data=json.dumps(command)))
        self.get_logger().info("cmd_nav %s" % command)


def main() -> None:
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)   # keep the context alive to send "land" on Ctrl-C
    node = RoosterFleetShim()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.control == "velocity":
            node._set_offboard(False)   # the request goes out now; nothing spins to read the answer
        node._cmd_nav({"action": "land"})
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
