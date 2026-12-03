#!/usr/bin/env python3
"""
sphera_evo_orbit_shot.py
========================
Fly the EVO drone in a Sphera ocean scenario to get an aerial shot of ships
already placed in the world: climb high above them, point the gimbal straight
down so the propellers stay out of frame, and either just hover for a framing
check or fly a slow orbit while recording video.

Two modes
---------
  --mode check   Climb directly above the ship centroid, hold there, aim the
                  gimbal down, grab ONE still frame, and keep hovering so you
                  can look at the frame and ask for a different altitude/FOV
                  before spending time on a full recording. Ctrl+C (or
                  --hold-seconds elapsing) lands the drone -- it does not just
                  stop and fall out of the sky.
  --mode orbit    Fly a slow circle of --radius metres around the ship
                  centroid at --altitude metres above them, gimbal held down
                  the whole time, recording continuous video to a .mkv file.
                  Lands explicitly at the end.

Prerequisites (do this in the Sphera UI first -- it's GUI-only, no service
call reproduces it): load an ocean scenario, place the ships, spawn the EVO
drone, press Play. Then **disconnect QGroundControl** -- only one process can
bind udp port 14550, and this script needs that port. Once the `EVO_1`
container exists, run this script.

Architecture notes -- see the `project_sphera_evo_px4_manual_flight` memory
for the full story of how this was worked out on 2026-09-01. This is a
*different* stack from the old Rooster/FALCON runbook (no `it` container, no
fcu_driver_interfaces) -- don't assume that documentation applies here, and
don't assume this script's blocking-I/O style applies to the lockstep
Isaac-Sim/Pegasus `px4_offboard.py` elsewhere in this repo either (that one is
non-blocking by necessity; this one is blocking by necessity -- see below).

  - Two containers: `sphera` (the simulator) and `EVO_<n>` (the drone's own
    backend, image `sphera-backend:...`). Everything runs on
    ROS_DOMAIN_ID=0 (default/unset) -- do NOT default to domain 9 out of
    habit from the old Rooster docs.
  - Inside EVO_1, `mavlink_mux.py` forwards the real vehicle's MAVLink onto
    `udpout:127.0.0.1:14550` -- QGC normally binds that port, so disconnect
    QGC first, then this script binds `udpin:0.0.0.0:14550` to receive it.
  - That 14550 stream also carries QGC's own relayed GCS heartbeat
    (sysid=255, compid=190, autopilot=MAV_AUTOPILOT_INVALID) mixed in with
    the real vehicle's (sysid=1, compid=1, autopilot=PX4). Always filter for
    sysid==1 before trusting a heartbeat.
  - `wait_heartbeat()` does not reliably populate target_system/component on
    a fresh connection -- read `.get_srcSystem()`/`.get_srcComponent()` off
    the received message directly.
  - This is a real (non-lockstep) MAVLink link, so a non-blocking recv poll
    can miss PX4's ~1Hz heartbeat often enough that a real, successful arm
    looks like a failure. Use short **blocking** reads
    (blocking=True, timeout=0.1) for heartbeat/mode/arm confirmation.
  - Position is Sphera-world ENU; MAVLink local setpoints are NED. Only
    *deltas* are converted (target ENU position minus the drone's own
    Sphera-state ENU position, rotated ENU->NED and added to the drone's
    current LOCAL_POSITION_NED) so this is correct regardless of where PX4's
    EKF origin sits relative to Sphera's world origin.
  - The EVO has a real 2-axis gimbal (`/EVO_1/gimbal/command/angle`,
    `/EVO_1/gimbal/command/fov`, `/EVO_1/gimbal/state`) independent of the
    airframe. Pointing the camera at the ships does NOT require flying the
    whole aircraft to a particular heading -- pitching the gimbal down is
    enough for an overhead shot. The gimbal command's yaw/pitch sign
    convention against world vs. body frame has NOT been confirmed live yet
    -- `--mode check` (target at near-nadir, straight down) sidesteps that
    ambiguity; `--mode orbit`'s gimbal-yaw-tracks-target math should be
    watched against `/EVO_1/gimbal/state` the first time it runs.
  - Stop short of the exact target -- flying into a ship trips Sphera's own
    damage simulation (MAVLink link killed, video packet loss ramped to
    100%) and needs a full drone respawn to recover. This script's orbit
    radius is exactly that standoff; don't shrink it near zero.
  - Ending the flight by just exiting the setpoint-streaming loop is
    uncontrolled -- PX4's offboard-loss failsafe takes over with nobody
    managing where it goes. Always land explicitly (this script does, via
    MAV_CMD_NAV_LAND, on normal completion AND on Ctrl+C/SIGTERM).
"""
from __future__ import annotations

import argparse
import getpass
import json
import math
import os
import signal
import sys
import time
from dataclasses import dataclass
from typing import Dict, Optional

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Vector3
from std_msgs.msg import Float32
from sphera_common_interfaces.msg import SpheraStatus, SpheraPawnState

from pymavlink import mavutil

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst, GObject  # noqa: E402


# --------------------------------------------------------------------------- constants

_PX4_CUSTOM_MAIN_MODE_OFFBOARD = 6
_MAV_MODE_FLAG_CUSTOM_MODE_ENABLED = 1
_CUSTOM_MAIN_MODE_SHIFT = 16

# SET_POSITION_TARGET_LOCAL_NED type_mask: use position + yaw, ignore
# velocity, acceleration and yaw-rate (bits 3-8 and 11).
_TYPE_MASK_POSITION_YAW = 0b100111111000
_MAV_FRAME_LOCAL_NED = 1

_SETPOINT_RATE_HZ = 10.0          # PX4 offboard needs > 2Hz
_ARM_CONFIRM_TIMEOUT_S = 10.0
_ARM_RETRY_PERIOD_S = 1.0
_DEBUG_HEARTBEAT = False
_OFFBOARD_CONFIRM_TIMEOUT_S = 5.0
_LANDED_ALT_TOLERANCE_M = 1.0

# Standoff so we never fly the exact ship position (see module docstring).
_MIN_ORBIT_RADIUS_M = 30.0


def _normalize(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def enu_delta_to_ned(d_east: float, d_north: float, d_up: float):
    """ENU delta -> NED delta. Axes only differ by sign/order, no origin
    assumption needed -- see module docstring."""
    return d_north, d_east, -d_up


# --------------------------------------------------------------------------- Sphera/ROS side

class SpheraLink(Node):
    """Ship discovery, drone Sphera-state, and gimbal control over ROS 2."""

    def __init__(self, drone_name: str, ship_filter: Optional[list]):
        super().__init__("sphera_evo_orbit_shot")
        self.drone_name = drone_name
        self.ship_filter = ship_filter
        user = getpass.getuser().replace("-", "_")

        self._status: Optional[SpheraStatus] = None
        self._ship_positions: Dict[str, SpheraPawnState] = {}
        self._drone_state: Optional[SpheraPawnState] = None
        self._ship_subs = {}

        self.create_subscription(
            SpheraStatus, f"/sphera/{user}/status", self._on_status, 10)
        self.create_subscription(
            SpheraPawnState, f"/{drone_name}/sphera/state", self._on_drone_state, 10)

        self.pub_gimbal_angle = self.create_publisher(
            Vector3, f"/{drone_name}/gimbal/command/angle", 10)
        self.pub_gimbal_fov = self.create_publisher(
            Float32, f"/{drone_name}/gimbal/command/fov", 10)
        self.sub_gimbal_state = self.create_subscription(
            Vector3, f"/{drone_name}/gimbal/state", self._on_gimbal_state, 10)
        self.last_gimbal_state: Optional[Vector3] = None

    def _on_status(self, msg: SpheraStatus):
        self._status = msg
        wanted = self.ship_filter
        for name in msg.pawns:
            if name == self.drone_name or name in self._ship_subs:
                continue
            is_ship = (name in wanted) if wanted else ("ship" in name.lower())
            if is_ship:
                self._ship_subs[name] = self.create_subscription(
                    SpheraPawnState, f"/{name}/sphera/state",
                    lambda m, n=name: self._ship_positions.__setitem__(n, m), 10)

    def _on_drone_state(self, msg: SpheraPawnState):
        self._drone_state = msg

    def _on_gimbal_state(self, msg: Vector3):
        self.last_gimbal_state = msg

    def set_gimbal(self, yaw_rad: float, pitch_rad: float, fov_deg: float):
        """yaw_rad/pitch_rad are the ANGLE ACTUALLY WANTED (pitch: negative =
        down). Confirmed live: the Sphera backend negates both axes of this
        command internally (documented in sphera_gimbal_ros2.py as
        "backend uses -msg->y" / "-msg->z") -- commanding pitch=-90 (down)
        with the sign passed straight through instead pointed the camera at
        the sky. Pre-negate here so the rest of this module can keep using
        the intuitive convention."""
        m = Vector3(x=0.0, y=float(-pitch_rad), z=float(-yaw_rad))
        self.pub_gimbal_angle.publish(m)
        self.pub_gimbal_fov.publish(Float32(data=float(math.radians(fov_deg))))

    def ships_known(self) -> bool:
        return bool(self._ship_subs) and len(self._ship_positions) == len(self._ship_subs)

    def ship_centroid(self):
        """Average (east, north, up) of every discovered ship."""
        pts = list(self._ship_positions.values())
        if not pts:
            return None
        ex = sum(p.location.x for p in pts) / len(pts)
        ny = sum(p.location.y for p in pts) / len(pts)
        up = sum(p.location.z for p in pts) / len(pts)
        return ex, ny, up

    def drone_enu(self):
        if self._drone_state is None:
            return None
        loc = self._drone_state.location
        return loc.x, loc.y, loc.z


def wait_for(node: SpheraLink, predicate, timeout_s: float, what: str):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        rclpy.spin_once(node, timeout_sec=0.2)
        if predicate():
            return True
    return False


# --------------------------------------------------------------------------- MAVLink side

@dataclass
class Telemetry:
    armed: bool = False
    offboard: bool = False
    north: float = 0.0
    east: float = 0.0
    down: float = 0.0
    yaw: float = 0.0
    landed_state: Optional[int] = None


class Px4Link:
    """Blocking-I/O MAVLink control -- see module docstring for why blocking,
    not the non-blocking style used against Isaac Sim elsewhere in this repo."""

    def __init__(self, port: int):
        self.master = mavutil.mavlink_connection(
            f"udpin:0.0.0.0:{port}", source_system=255, source_component=191)
        self.target_system = None
        self.target_component = None
        self.telem = Telemetry()

    def wait_for_vehicle(self, timeout_s: float = 15.0):
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            msg = self.master.recv_match(type="HEARTBEAT", blocking=True, timeout=1.0)
            if msg is None:
                continue
            if (msg.get_srcSystem() == 1
                    and msg.autopilot == mavutil.mavlink.MAV_AUTOPILOT_PX4):
                self.target_system = msg.get_srcSystem()
                self.target_component = msg.get_srcComponent()
                self._update_telem_from_heartbeat(msg)
                return True
        return False

    def _update_telem_from_heartbeat(self, msg):
        self.telem.armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
        main_mode = (msg.custom_mode >> _CUSTOM_MAIN_MODE_SHIFT) & 0xFF
        self.telem.offboard = (
            bool(msg.base_mode & _MAV_MODE_FLAG_CUSTOM_MODE_ENABLED)
            and main_mode == _PX4_CUSTOM_MAIN_MODE_OFFBOARD
        )
        if _DEBUG_HEARTBEAT:
            print(f"  [HB dbg] base_mode={msg.base_mode} custom_mode={msg.custom_mode} "
                  f"main_mode={main_mode} armed={self.telem.armed} offboard={self.telem.offboard}",
                  file=sys.stderr)

    def poll(self):
        """Drain a few pending messages, updating telemetry. Non-fatal if empty."""
        for _ in range(20):
            msg = self.master.recv_match(blocking=True, timeout=0.02)
            if msg is None:
                break
            t = msg.get_type()
            if t == "HEARTBEAT" and msg.get_srcSystem() == 1:
                self._update_telem_from_heartbeat(msg)
            elif t == "LOCAL_POSITION_NED":
                self.telem.north, self.telem.east, self.telem.down = msg.x, msg.y, msg.z
            elif t == "ATTITUDE":
                self.telem.yaw = msg.yaw
            elif t == "EXTENDED_SYS_STATE":
                self.telem.landed_state = msg.landed_state
            elif t == "COMMAND_ACK":
                print(f"  COMMAND_ACK: command={msg.command} result={msg.result}",
                      file=sys.stderr)
            elif t == "STATUSTEXT":
                print(f"  STATUSTEXT: {msg.text}", file=sys.stderr)

    def send_setpoint(self, north, east, down, yaw):
        self.master.mav.set_position_target_local_ned_send(
            0, self.target_system, self.target_component, _MAV_FRAME_LOCAL_NED,
            _TYPE_MASK_POSITION_YAW,
            north, east, down, 0, 0, 0, 0, 0, 0, yaw, 0,
        )

    def prime_setpoint_stream(self, hold_north, hold_east, hold_down, hold_yaw,
                               seconds: float = 2.0):
        """Send the same hold setpoint at the offboard rate for a bit before
        ever requesting arm/Offboard -- PX4 requires the stream flowing
        *before* it will accept either."""
        period = 1.0 / _SETPOINT_RATE_HZ
        deadline = time.time() + seconds
        while time.time() < deadline:
            self.send_setpoint(hold_north, hold_east, hold_down, hold_yaw)
            self.poll()
            time.sleep(period)

    def _send_arm_command(self):
        self.master.mav.command_long_send(
            self.target_system, self.target_component,
            mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0,
            1, 0, 0, 0, 0, 0, 0,
        )

    def arm(self, hold_north, hold_east, hold_down, hold_yaw):
        period = 1.0 / _SETPOINT_RATE_HZ
        deadline = time.time() + _ARM_CONFIRM_TIMEOUT_S
        last_arm_attempt = 0.0
        while time.time() < deadline:
            # Keep streaming even while waiting for the arm confirmation --
            # PX4 can drop the vehicle out of a mode it thinks has gone
            # silent, and we're about to need Offboard accepted right after.
            self.send_setpoint(hold_north, hold_east, hold_down, hold_yaw)
            # Retry the arm request itself -- a TEMPORARILY_REJECTED result
            # (e.g. EKF/prearm check not settled yet) often clears within a
            # second or two, and a single fire-and-forget request would
            # otherwise time out for no permanent reason.
            if time.time() - last_arm_attempt >= _ARM_RETRY_PERIOD_S:
                self._send_arm_command()
                last_arm_attempt = time.time()
            self.poll()
            if self.telem.armed:
                return True
            time.sleep(period)
        return False

    def _send_offboard_mode_command(self):
        # The legacy SET_MODE message (id 11), not a COMMAND_LONG
        # MAV_CMD_DO_SET_MODE -- this is what the proven-working
        # fly_to_ship.py from the 2026-09-01 session used. PX4's COMMAND_LONG
        # path for DO_SET_MODE goes through an extra validity gate on the
        # offboard control mode that the direct SET_MODE handler doesn't,
        # and was confirmed flaky here (silently failed 2 of 3 real
        # attempts despite an ACCEPTED COMMAND_ACK each time).
        self.master.mav.set_mode_send(
            self.target_system,
            _MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
            _PX4_CUSTOM_MAIN_MODE_OFFBOARD << _CUSTOM_MAIN_MODE_SHIFT,
        )

    def set_offboard(self, hold_north, hold_east, hold_down, hold_yaw):
        """Request Offboard while continuing to stream the hold setpoint --
        PX4 rejects (or immediately reverts) the mode switch if the setpoint
        stream isn't flowing *during* the switch, not just before it."""
        period = 1.0 / _SETPOINT_RATE_HZ
        deadline = time.time() + _OFFBOARD_CONFIRM_TIMEOUT_S
        last_attempt = 0.0
        while time.time() < deadline:
            self.send_setpoint(hold_north, hold_east, hold_down, hold_yaw)
            if time.time() - last_attempt >= _ARM_RETRY_PERIOD_S:
                self._send_offboard_mode_command()
                last_attempt = time.time()
            self.poll()
            if self.telem.offboard:
                return True
            time.sleep(period)
        return False

    def land(self):
        print("Landing ...", file=sys.stderr)
        self.master.mav.command_long_send(
            self.target_system, self.target_component,
            mavutil.mavlink.MAV_CMD_NAV_LAND, 0, 0, 0, 0, 0, 0, 0, 0,
        )
        deadline = time.time() + 60.0
        while time.time() < deadline:
            self.poll()
            if self.telem.landed_state == 1:  # LANDED_STATE_ON_GROUND
                print("Landed.", file=sys.stderr)
                return True
            time.sleep(0.1)
        print("WARNING: landing not confirmed within timeout.", file=sys.stderr)
        return False


# --------------------------------------------------------------------------- video recording

class VideoRecorder:
    """GDP-over-TCP -> matroskamux recording, with a synthetic-PTS pad probe.

    The GDP stream carries no usable PTS (both mp4mux and matroskamux drop
    every buffer fed straight from gdpdepay). matroskamux (not mp4mux) is the
    container choice: it stays valid/playable even if the process dies
    ungracefully, whereas mp4mux needs a clean EOS to write its moov atom.
    """

    def __init__(self, camera_port: int, output_path: str, fps: int = 30):
        Gst.init(None)
        self.output_path = output_path
        self.frame_count = 0
        pipeline_str = (
            f"tcpclientsrc host=127.0.0.1 port={camera_port} ! "
            f"gdpdepay name=depay ! videoconvert ! "
            f"x264enc tune=zerolatency ! matroskamux ! "
            f"filesink location={output_path}"
        )
        self.pipeline = Gst.parse_launch(pipeline_str)
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message::error", self._on_error)

        depay = self.pipeline.get_by_name("depay")
        srcpad = depay.get_static_pad("src")
        srcpad.add_probe(Gst.PadProbeType.EVENT_DOWNSTREAM, self._on_event, None)
        srcpad.add_probe(Gst.PadProbeType.BUFFER, self._on_buffer, None, fps)

        self.loop = GObject.MainLoop()
        import threading
        self.thread = threading.Thread(target=self.loop.run, daemon=True)
        self.thread.start()
        self.pipeline.set_state(Gst.State.PLAYING)

    def _on_error(self, bus, message):
        err, debug = message.parse_error()
        print(f"GStreamer ERROR: {err.message} ({debug})", file=sys.stderr)

    def _on_event(self, pad, info, user_data):
        event = info.get_event()
        if event.type == Gst.EventType.SEGMENT:
            segment = event.parse_segment()
            if segment.format != Gst.Format.TIME:
                return Gst.PadProbeReturn.DROP
        return Gst.PadProbeReturn.OK

    def _on_buffer(self, pad, info, user_data, fps):
        buf = info.get_buffer()
        if not buf:
            return Gst.PadProbeReturn.OK
        if self.frame_count == 0:
            segment = Gst.Segment()
            segment.init(Gst.Format.TIME)
            pad.push_event(Gst.Event.new_segment(segment))
        frame_duration = Gst.SECOND // fps
        buf.pts = self.frame_count * frame_duration
        buf.duration = frame_duration
        self.frame_count += 1
        return Gst.PadProbeReturn.OK

    def stop(self):
        self.pipeline.send_event(Gst.Event.new_eos())
        time.sleep(1.0)
        self.pipeline.set_state(Gst.State.NULL)
        self.loop.quit()
        self.thread.join(timeout=2.0)
        print(f"Recorded {self.frame_count} frames -> {self.output_path}", file=sys.stderr)


def grab_single_frame(camera_port: int, output_path: str, timeout_s: float = 10.0) -> bool:
    """One-shot JPEG snapshot from the camera stream for a framing check."""
    Gst.init(None)
    pipeline_str = (
        f"tcpclientsrc host=127.0.0.1 port={camera_port} ! "
        f"gdpdepay ! videoconvert ! jpegenc ! "
        f"appsink name=sink emit-signals=true max-buffers=1 drop=false sync=false"
    )
    pipeline = Gst.parse_launch(pipeline_str)
    sink = pipeline.get_by_name("sink")
    got = {"done": False}

    def on_sample(appsink):
        sample = appsink.emit("pull-sample")
        buf = sample.get_buffer()
        ok, mapinfo = buf.map(Gst.MapFlags.READ)
        if ok:
            with open(output_path, "wb") as f:
                f.write(mapinfo.data)
            buf.unmap(mapinfo)
            got["done"] = True
        return Gst.FlowReturn.OK

    sink.connect("new-sample", on_sample)
    pipeline.set_state(Gst.State.PLAYING)
    deadline = time.time() + timeout_s
    while time.time() < deadline and not got["done"]:
        time.sleep(0.05)
    pipeline.set_state(Gst.State.NULL)
    return got["done"]


# --------------------------------------------------------------------------- main flight logic

def climb_to(px4: Px4Link, sphera: SpheraLink, target_east, target_north, target_up,
             tolerance_m: float = 3.0, timeout_s: float = 60.0) -> bool:
    """Stream position setpoints toward one target ENU point until within
    tolerance, holding current yaw (gimbal handles pointing, not airframe)."""
    period = 1.0 / _SETPOINT_RATE_HZ
    deadline = time.time() + timeout_s
    t0 = time.time()
    last_progress = 0.0
    while time.time() < deadline:
        rclpy.spin_once(sphera, timeout_sec=0.0)
        px4.poll()
        drone_enu = sphera.drone_enu()
        if drone_enu is None:
            time.sleep(period)
            continue
        d_east = target_east - drone_enu[0]
        d_north = target_north - drone_enu[1]
        d_up = target_up - drone_enu[2]
        dn, de, dd = enu_delta_to_ned(d_east, d_north, d_up)
        px4.send_setpoint(px4.telem.north + dn, px4.telem.east + de,
                           px4.telem.down + dd, px4.telem.yaw)
        dist = math.sqrt(d_east ** 2 + d_north ** 2 + d_up ** 2)
        now = time.time()
        if now - last_progress > 5.0:
            print(f"  climbing/transiting: alt_up={drone_enu[2]:.1f}m dist_remaining="
                  f"{dist:.1f}m elapsed={now - t0:.0f}s", file=sys.stderr)
            last_progress = now
        if dist < tolerance_m:
            return True
        time.sleep(period)
    return False


def _load_control_file(control_path, state):
    """Merge any keys present in the control JSON onto `state` (a dict with
    altitude_m, gimbal_pitch_deg, fov_deg, standoff_m, bearing_deg). Silently
    ignores a missing/unparseable file -- this is a live tuning knob, not a
    required input."""
    if not control_path or not os.path.exists(control_path):
        return False
    try:
        mtime = os.path.getmtime(control_path)
        if mtime == state.get("_mtime"):
            return False
        with open(control_path) as f:
            data = json.load(f)
        for key in ("altitude_m", "gimbal_pitch_deg", "gimbal_yaw_deg", "fov_deg",
                    "standoff_m", "bearing_deg", "yaw_trim_deg"):
            if key in data:
                state[key] = float(data[key])
        state["_mtime"] = mtime
        return True
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def hold_check_mode(px4: Px4Link, sphera: SpheraLink, ship_east, ship_north, ship_up,
                     initial_altitude_m, initial_gimbal_pitch_deg, initial_fov_deg,
                     hold_seconds: float, snapshot_path: str, camera_port: int,
                     grab_snapshot: bool = False, control_path: str = None,
                     initial_standoff_m: float = 0.0, initial_bearing_deg: float = 0.0,
                     initial_yaw_trim_deg: float = 0.0):
    """Hold near the ship centroid with the gimbal aimed down/diagonal.

    Re-reads `control_path` (a small JSON file) periodically so altitude,
    gimbal pitch/FOV, and horizontal standoff/bearing (for an oblique/
    "diagonal" view instead of strict overhead) can be tuned live without
    interrupting the flight or the MAVLink connection -- restarting the
    whole climb is expensive (minutes) and has twice ended in an unwanted
    splashdown, so prefer this over a restart for any framing tweak.

    By default does NOT grab a local snapshot -- judge the framing directly
    from Sphera's own UI (the drone's live camera view) instead; pass
    grab_snapshot=True to also save one frame to snapshot_path.
    """
    state = {
        "altitude_m": initial_altitude_m,
        "gimbal_pitch_deg": initial_gimbal_pitch_deg,
        "gimbal_yaw_deg": 0.0,
        "fov_deg": initial_fov_deg,
        "standoff_m": initial_standoff_m,
        "bearing_deg": initial_bearing_deg,
        "yaw_trim_deg": initial_yaw_trim_deg,
    }
    if control_path:
        try:
            os.makedirs(os.path.dirname(control_path) or ".", exist_ok=True)
            with open(control_path, "w") as f:
                json.dump({k: v for k, v in state.items() if not k.startswith("_")}, f, indent=2)
            state["_mtime"] = os.path.getmtime(control_path)
            print(f"Live tuning: edit {control_path} to change altitude_m/"
                  f"gimbal_pitch_deg/gimbal_yaw_deg/fov_deg/standoff_m/"
                  f"bearing_deg without restarting. gimbal_yaw_deg's frame "
                  f"convention (body- vs world-relative) is UNVERIFIED -- "
                  f"sweep it live and watch Sphera's own camera view rather "
                  f"than trusting a computed value.", file=sys.stderr)
        except OSError as e:
            print(f"Could not write control file {control_path}: {e}", file=sys.stderr)

    print("Holding above target. Aiming gimbal down ...", file=sys.stderr)
    period = 1.0 / _SETPOINT_RATE_HZ
    t0 = time.time()
    snapshot_taken = not grab_snapshot
    last_progress = 0.0
    last_control_check = 0.0
    while hold_seconds <= 0 or (time.time() - t0) < hold_seconds:
        rclpy.spin_once(sphera, timeout_sec=0.0)
        px4.poll()

        now = time.time()
        if control_path and now - last_control_check > 1.0:
            if _load_control_file(control_path, state):
                print(f"  control update: altitude_m={state['altitude_m']:.0f} "
                      f"gimbal_pitch_deg={state['gimbal_pitch_deg']:.0f} "
                      f"fov_deg={state['fov_deg']:.0f} standoff_m={state['standoff_m']:.0f} "
                      f"bearing_deg={state['bearing_deg']:.0f}", file=sys.stderr)
            last_control_check = now

        bearing_rad = math.radians(state["bearing_deg"])
        target_east = ship_east + state["standoff_m"] * math.sin(bearing_rad)
        target_north = ship_north + state["standoff_m"] * math.cos(bearing_rad)
        target_up = ship_up + state["altitude_m"]
        gimbal_pitch_rad = math.radians(state["gimbal_pitch_deg"])

        drone_enu = sphera.drone_enu()
        if drone_enu is not None:
            d_east = target_east - drone_enu[0]
            d_north = target_north - drone_enu[1]
            d_up = target_up - drone_enu[2]
            dn, de, dd = enu_delta_to_ned(d_east, d_north, d_up)
            # Yaw the AIRFRAME toward the ship centroid (not the standoff
            # waypoint) every tick -- this is what the proven 2026-09-01
            # flight actually did. Gimbal yaw alone was confirmed to have a
            # limited travel range (commanding 180 degrees only reached
            # ~-51 degrees) and cannot cover an arbitrary standoff direction
            # on its own; let the airframe do the heavy lifting and leave
            # gimbal_yaw_deg as a small trim only.
            ship_d_east = ship_east - drone_enu[0]
            ship_d_north = ship_north - drone_enu[1]
            yaw_to_ship = math.atan2(ship_d_east, ship_d_north)
            # yaw_trim_deg is a live-tunable correction ADDED on top of the
            # geometrically-computed bearing -- covers a camera mount that
            # isn't perfectly nose-aligned (confirmed the airframe itself
            # points exactly at the ship bearing; the camera still wasn't
            # framing them, and the gimbal's own yaw axis doesn't respond at
            # all to commands, so a body-relative mount offset is the
            # remaining explanation).
            yaw_cmd = _normalize(yaw_to_ship + math.radians(state.get("yaw_trim_deg", 0.0)))
            px4.send_setpoint(px4.telem.north + dn, px4.telem.east + de,
                               px4.telem.down + dd, yaw_cmd)
            if now - last_progress > 5.0:
                print(f"  holding: alt_up={drone_enu[2]:.1f}m dist_to_target="
                      f"{math.sqrt(d_east**2 + d_north**2 + d_up**2):.1f}m "
                      f"elapsed={now - t0:.0f}s", file=sys.stderr)
                last_progress = now
        sphera.set_gimbal(math.radians(state["gimbal_yaw_deg"]), gimbal_pitch_rad,
                           state["fov_deg"])
        if not snapshot_taken and (time.time() - t0) > 5.0:
            # Give the gimbal a few seconds to actually reach the commanded
            # angle before we grab the frame.
            print("Grabbing framing snapshot ...", file=sys.stderr)
            ok = grab_single_frame(camera_port, snapshot_path)
            print(f"Snapshot {'saved to ' + snapshot_path if ok else 'FAILED'}",
                  file=sys.stderr)
            snapshot_taken = True
        time.sleep(period)


def run_orbit(px4: Px4Link, sphera: SpheraLink, center_east, center_north, target_up,
              radius_m, revolutions, seconds_per_rev, gimbal_pitch_rad, fov_deg,
              recorder: VideoRecorder):
    print(f"Orbiting: radius={radius_m}m altitude_up={target_up}m "
          f"revolutions={revolutions} ({seconds_per_rev}s/rev)", file=sys.stderr)
    period = 1.0 / _SETPOINT_RATE_HZ
    total_seconds = revolutions * seconds_per_rev
    t0 = time.time()
    while (time.time() - t0) < total_seconds:
        rclpy.spin_once(sphera, timeout_sec=0.0)
        px4.poll()
        t = time.time() - t0
        angle = 2 * math.pi * (t / seconds_per_rev)
        target_east = center_east + radius_m * math.sin(angle)
        target_north = center_north + radius_m * math.cos(angle)

        drone_enu = sphera.drone_enu()
        if drone_enu is not None:
            d_east = target_east - drone_enu[0]
            d_north = target_north - drone_enu[1]
            d_up = target_up - drone_enu[2]
            dn, de, dd = enu_delta_to_ned(d_east, d_north, d_up)
            # Face the direction of travel; the gimbal (not the airframe)
            # keeps the camera pointed at the ship centroid.
            yaw = _normalize(angle + math.pi / 2)
            px4.send_setpoint(px4.telem.north + dn, px4.telem.east + de,
                               px4.telem.down + dd, yaw)

            # Gimbal yaw command is relative to the airframe heading (per
            # sphera_gimbal_ros2.py's own demo) -- point it back toward the
            # centroid to cancel the airframe's own rotation, so the ships
            # stay centred through the whole orbit. UNVERIFIED sign/frame
            # convention -- watch /EVO_1/gimbal/state the first time this
            # runs and flip the sign below if the ships drift out of frame.
            bearing_to_center = math.atan2(-d_east, -d_north)
            gimbal_yaw = _normalize(bearing_to_center - yaw)
            sphera.set_gimbal(gimbal_yaw, gimbal_pitch_rad, fov_deg)
        time.sleep(period)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["check", "orbit"], required=True)
    ap.add_argument("--drone-name", default="EVO_1")
    ap.add_argument("--mavlink-port", type=int, default=14550)
    ap.add_argument("--camera-port", type=int, default=5001)
    ap.add_argument("--ships", default="",
                     help="Comma-separated exact ship names. Default: "
                          "auto-discover any pawn whose name contains 'ship'.")
    ap.add_argument("--altitude", type=float, required=True,
                     help="Metres above the ships' average height.")
    ap.add_argument("--radius", type=float, default=_MIN_ORBIT_RADIUS_M,
                     help="Orbit radius in metres (--mode orbit only).")
    ap.add_argument("--revolutions", type=float, default=2.0)
    ap.add_argument("--seconds-per-rev", type=float, default=120.0)
    ap.add_argument("--gimbal-pitch-deg", type=float, default=-90.0,
                     help="Negative = looking down. -90 = straight down.")
    ap.add_argument("--fov-deg", type=float, default=45.0)
    ap.add_argument("--hold-seconds", type=float, default=0.0,
                     help="--mode check only. 0 = hold until Ctrl+C.")
    ap.add_argument("--grab-snapshot", action="store_true",
                     help="--mode check only. Also save one local still frame "
                          "(--output). Default off -- judge framing from "
                          "Sphera's own UI instead.")
    ap.add_argument("--control-file", default=os.path.expanduser(
                         "~/.cache/evo_check_control.json"),
                     help="--mode check only. JSON file polled ~1Hz for live "
                          "altitude_m/gimbal_pitch_deg/fov_deg/standoff_m/"
                          "bearing_deg updates -- edit it to retune without "
                          "restarting the flight. Pass '' to disable.")
    ap.add_argument("--standoff-m", type=float, default=0.0,
                     help="--mode check only. Initial horizontal distance "
                          "from the ship centroid, for an oblique/'diagonal' "
                          "view instead of strict overhead.")
    ap.add_argument("--bearing-deg", type=float, default=0.0,
                     help="--mode check only. Compass bearing (0=N, 90=E) "
                          "from the ship centroid to the standoff point.")
    ap.add_argument("--yaw-trim-deg", type=float, default=0.0,
                     help="--mode check only. Added on top of the computed "
                          "airframe bearing toward the ships -- covers a "
                          "camera mount that isn't perfectly nose-aligned. "
                          "Try 180 first (mounted backward).")
    ap.add_argument("--land-at-end", action="store_true",
                     help="Command an explicit landing at whatever XY the "
                          "flight ends at. Default off: we don't know where "
                          "the actual solid deck/pad is vs. open water at that "
                          "point, and an explicit land has put the vehicle in "
                          "the ocean twice (confirmed live) -- default is to "
                          "just hold in place and leave it to you to land/"
                          "respawn from the Sphera UI once you're done "
                          "looking. Ctrl+C still stops the script either way.")
    ap.add_argument("--output", default="",
                     help="--mode orbit: .mkv path. --mode check: .jpg path "
                          "(only used with --grab-snapshot).")
    args = ap.parse_args()

    if args.mode == "orbit" and args.radius < _MIN_ORBIT_RADIUS_M:
        print(f"Refusing radius < {_MIN_ORBIT_RADIUS_M}m -- too close to the "
              f"ships, risks the collision/damage-sim failure mode.", file=sys.stderr)
        sys.exit(1)

    from datetime import datetime
    stamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    if not args.output:
        base = os.path.expanduser("~/SpheraAssets/data")
        os.makedirs(base, exist_ok=True)
        ext = "jpg" if args.mode == "check" else "mkv"
        args.output = os.path.join(base, f"orbit_shot_{stamp}.{ext}")

    ship_filter = [s.strip() for s in args.ships.split(",") if s.strip()] or None

    rclpy.init()
    sphera = SpheraLink(args.drone_name, ship_filter)

    print("Waiting for ship/drone Sphera-state ...", file=sys.stderr)
    if not wait_for(sphera, sphera.ships_known, 15.0, "ship discovery"):
        print("No ships discovered via /sphera/<user>/status pawns list -- "
              "pass --ships explicitly with the actor name(s) you placed.",
              file=sys.stderr)
        rclpy.shutdown()
        sys.exit(1)
    if not wait_for(sphera, lambda: sphera.drone_enu() is not None, 10.0, "drone state"):
        print(f"No /{args.drone_name}/sphera/state -- is the drone actually "
              f"spawned under that name?", file=sys.stderr)
        rclpy.shutdown()
        sys.exit(1)

    center_east, center_north, ship_up = sphera.ship_centroid()
    target_up = ship_up + args.altitude
    print(f"Ship centroid: east={center_east:.1f} north={center_north:.1f} "
          f"up={ship_up:.1f} -> target altitude up={target_up:.1f}", file=sys.stderr)

    print(f"Connecting to MAVLink on udpin:0.0.0.0:{args.mavlink_port} "
          f"(disconnect QGroundControl first) ...", file=sys.stderr)
    px4 = Px4Link(args.mavlink_port)
    if not px4.wait_for_vehicle():
        print("No PX4 heartbeat (sysid=1) seen -- is QGC still holding the "
              "port, or is EVO_1 not up yet?", file=sys.stderr)
        rclpy.shutdown()
        sys.exit(1)
    print(f"Vehicle found: sysid={px4.target_system} compid={px4.target_component}",
          file=sys.stderr)

    recorder = None

    def handle_signal(signum, frame):
        if recorder is not None:
            recorder.stop()
        if args.land_at_end:
            print(f"\nSignal {signum} -- landing before exit ...", file=sys.stderr)
            px4.land()
        else:
            print(f"\nSignal {signum} -- exiting without landing (pass "
                  f"--land-at-end to land here instead). Offboard streaming "
                  f"stops now; PX4's own failsafe takes over. Land/respawn "
                  f"from the Sphera UI when you're done.", file=sys.stderr)
        rclpy.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    px4.master.mav.command_long_send(
        px4.target_system, px4.target_component,
        mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
        mavutil.mavlink.MAVLINK_MSG_ID_LOCAL_POSITION_NED,
        int(1e6 / _SETPOINT_RATE_HZ), 0, 0, 0, 0, 0)
    px4.master.mav.command_long_send(
        px4.target_system, px4.target_component,
        mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
        mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE,
        int(1e6 / _SETPOINT_RATE_HZ), 0, 0, 0, 0, 0)
    for _ in range(20):
        px4.poll()
        time.sleep(0.05)
    print(f"Current local NED: north={px4.telem.north:.1f} east={px4.telem.east:.1f} "
          f"down={px4.telem.down:.1f}", file=sys.stderr)
    hold_n, hold_e, hold_d, hold_yaw = px4.telem.north, px4.telem.east, px4.telem.down, px4.telem.yaw

    # PX4 requires the setpoint stream flowing *before* it will accept either
    # arm or the Offboard mode switch, and continuously *during* both -- prime
    # it first, then keep holding the same setpoint through both requests
    # (arm()/set_offboard() do this internally too; this covers the gap
    # between them).
    print("Priming Offboard setpoint stream ...", file=sys.stderr)
    px4.prime_setpoint_stream(hold_n, hold_e, hold_d, hold_yaw)

    if not px4.arm(hold_n, hold_e, hold_d, hold_yaw):
        print("Arming failed/timed out.", file=sys.stderr)
        rclpy.shutdown()
        sys.exit(1)
    print("Armed.", file=sys.stderr)

    # Confirmed flaky (2 failures / 5 real attempts) even with the fixed
    # set_mode_send call -- retry a few times with fresh priming between
    # attempts before giving up, rather than landing on the first miss.
    offboard_ok = False
    for attempt in range(1, 4):
        if px4.set_offboard(hold_n, hold_e, hold_d, hold_yaw):
            offboard_ok = True
            break
        print(f"Offboard attempt {attempt}/3 rejected/timed out -- "
              f"re-priming and retrying ...", file=sys.stderr)
        px4.prime_setpoint_stream(hold_n, hold_e, hold_d, hold_yaw, seconds=2.0)
    if not offboard_ok:
        print("Offboard mode rejected after 3 attempts.", file=sys.stderr)
        px4.land()
        rclpy.shutdown()
        sys.exit(1)
    print("Offboard engaged.", file=sys.stderr)

    # Only now actually climb -- straight up over the drone's own current
    # position, before ever commanding a horizontal move, so we never fly low
    # over the ships.
    drone_enu = sphera.drone_enu()
    climb_to(px4, sphera, drone_enu[0], drone_enu[1], target_up, timeout_s=180.0)

    if args.mode == "check":
        # Go straight to the intended standoff point, not dead-overhead the
        # ships first -- on a restart (recovering from a bad offboard switch,
        # a code update, etc.) the vehicle may already be near a large
        # standoff, and detouring back to centroid-overhead first wastes a
        # full there-and-back trip for no reason (confirmed live: cost
        # several extra minutes doing exactly that).
        initial_bearing_rad = math.radians(args.bearing_deg)
        first_east = center_east + args.standoff_m * math.sin(initial_bearing_rad)
        first_north = center_north + args.standoff_m * math.cos(initial_bearing_rad)
        climb_to(px4, sphera, first_east, first_north, target_up, timeout_s=180.0)
        hold_check_mode(px4, sphera, center_east, center_north, ship_up,
                         args.altitude, args.gimbal_pitch_deg, args.fov_deg,
                         args.hold_seconds, args.output, args.camera_port,
                         grab_snapshot=args.grab_snapshot,
                         control_path=args.control_file or None,
                         initial_standoff_m=args.standoff_m,
                         initial_bearing_deg=args.bearing_deg,
                         initial_yaw_trim_deg=args.yaw_trim_deg)
    else:
        # Move to the start of the orbit circle before recording.
        start_east = center_east
        start_north = center_north + args.radius
        climb_to(px4, sphera, start_east, start_north, target_up, timeout_s=180.0)

        recorder = VideoRecorder(args.camera_port, args.output)
        gimbal_pitch_rad = math.radians(args.gimbal_pitch_deg)
        run_orbit(px4, sphera, center_east, center_north, target_up,
                  args.radius, args.revolutions, args.seconds_per_rev,
                  gimbal_pitch_rad, args.fov_deg, recorder)
        recorder.stop()

    if args.land_at_end:
        px4.land()
    else:
        print("Done. Not landing (pass --land-at-end to land here) -- "
              "holding in place. Land/respawn from the Sphera UI, or Ctrl+C "
              "which leaves it to PX4's own failsafe.", file=sys.stderr)
        try:
            while True:
                rclpy.spin_once(sphera, timeout_sec=0.0)
                px4.poll()
                drone_enu = sphera.drone_enu()
                if drone_enu is not None:
                    d_east = center_east - drone_enu[0]
                    d_north = center_north - drone_enu[1]
                    d_up = target_up - drone_enu[2]
                    dn, de, dd = enu_delta_to_ned(d_east, d_north, d_up)
                    px4.send_setpoint(px4.telem.north + dn, px4.telem.east + de,
                                       px4.telem.down + dd, px4.telem.yaw)
                time.sleep(1.0 / _SETPOINT_RATE_HZ)
        except KeyboardInterrupt:
            pass
    rclpy.shutdown()


if __name__ == "__main__":
    main()
