"""One drone's cooperative exploration, ROS-free: depth and pose in, velocity and messages out.

Holds altitude, flies one target at a time, and replans when it arrives, when a
peer claimed the spot first, when the route becomes unsafe or when it times out.
With `sharing=False` it neither sends nor reads peer messages: the no-sharing arm.
A search run names `search_label`: once anyone reports that label every drone hovers ("found"); the
report is sent and read in every arm, as it ends the mission.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

from sparx_agency.core.common.types import Intrinsics, Pose2D, normalize_angle
from sparx_agency.core.planning.exploration.fleet.claims import ClaimBoard, ClaimSettings
from sparx_agency.core.planning.exploration.fleet.codec import decode, encode
from sparx_agency.core.planning.exploration.fleet.detections import DetectionBoard
from sparx_agency.core.planning.exploration.fleet.falcon_step import FleetFalconStep, Target
from sparx_agency.core.planning.exploration.fleet.fleet_state import FleetState
from sparx_agency.core.planning.exploration.fleet.messages import (
    Capabilities, Detection, FailedViewpoint, Intent, PoseReport, Status)
from sparx_agency.core.planning.exploration.fleet.own_map import BodyPose, OwnMap
from sparx_agency.core.planning.exploration.fleet.search_prior import PriorSettings, attractors, prior_scale
from sparx_agency.core.planning.objnav.types.camera import CameraSpec
from sparx_agency.core.planning.objnav.types.pose import AgentPose
from sparx_agency.core.planning.trackers.multi_axis_follower.follower import MultiAxisFollower
from sparx_agency.core.planning.trackers.multi_axis_follower.params import MultiAxisFollowerParams


PEER_POSE_TTL_S = 3.0   # six missed 0.5 s pose reports
# OwnMap skips frames whose camera is within max depth of the map box, so a target there is never
# mapped; the slack covers the camera's forward offset and arrival tolerance (20.12 night, n04_on).
EDGE_SLACK_M = 1.0


@dataclass(frozen=True)
class ExplorerSettings:
    flight_altitude_m: float = 1.2
    altitude_gain: float = 1.0
    max_climb_mps: float = 0.4
    altitude_tolerance_m: float = 0.25
    arrival_m: float = 0.4
    facing_tolerance_rad: float = math.radians(20)
    turn_gain: float = 1.2
    max_yaw_rate: float = 0.8
    target_timeout_s: float = 45.0
    min_replan_interval_s: float = 0.5
    pose_period_s: float = 0.5
    map_period_s: float = 1.0
    capabilities_period_s: float = 10.0
    look_around_rad: float = 2 * math.pi
    max_in_place_targets: int = 3
    stuck_window_s: float = 8.0
    stuck_min_progress_m: float = 0.2
    # Pinned against a wall the drone cannot turn either (run 20261221_105931: R2 asked 0.6 rad/s for 60 s).
    stuck_turn_min_rad: float = 1.0   # commanded turn in a window before a frozen heading counts
    stuck_turn_fraction: float = 0.25
    blocked_ahead_m: float = 0.5
    # This many stuck events within repeat_stuck_radius_m: stop aiming that way at all,
    # not one rejected viewpoint at a time.
    repeat_stuck_count: int = 3
    repeat_stuck_radius_m: float = 0.5
    blocked_region_radius_m: float = 1.0   # centred this far along the push, so it reaches 2 m ahead
    backoff_speed_mps: float = 0.2
    backoff_s: float = 2.0
    sharing: bool = True
    search_label: str = ""
    prior: PriorSettings = PriorSettings()


@dataclass(frozen=True)
class VelocityCommand:
    """Body FLU, yaw-aligned: what /<ns>/cmd_vel takes on SJTU."""
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    wz: float = 0.0


class FleetExplorer:

    def __init__(self, capabilities: Capabilities, own_map: OwnMap, step: FleetFalconStep,
                 settings: ExplorerSettings = ExplorerSettings(),
                 follower: MultiAxisFollowerParams = MultiAxisFollowerParams(),
                 claims: ClaimSettings = ClaimSettings()):
        self.id = capabilities.drone_id
        self.capabilities = capabilities
        self.own_map = own_map
        self.step = step
        self.settings = settings
        # Multi-axis, not the one-axis WaypointFollower: SJTU takes vx, vy and wz together,
        # and the one-axis yaw bursts assume an XTEND coast that drifts it off the safe line.
        self.follower = MultiAxisFollower(follower)
        self.state = FleetState(self.id, own_map.settings.empty_shared_grid(),
                                ClaimBoard(self.id, claims), DetectionBoard())
        self.target: Optional[Target] = None
        self.intent: Optional[Intent] = None
        self.mode = "mapping"
        self._camera: Optional[CameraSpec] = None
        self._target_since = 0.0
        self._last_plan = -math.inf
        self._last_sent = {"pose": -math.inf, "map": -math.inf, "capabilities": -math.inf}
        self._outbox: List[str] = []
        self._plans = 0
        self._turned_rad = 0.0
        self._in_place = 0
        self._push: List[Tuple[float, float, float]] = []   # (t, x, y) while commanding translation
        self._turn: List[Tuple[float, float, float]] = []   # (t, yaw, wz) while turning in place
        self._push_heading = 0.0
        self._now = 0.0
        self._backoff_until = -math.inf
        self.stuck_events = 0
        self.stuck_log: List[dict] = []
        self._stuck_window = (0.0, 0.0)   # push: (net displacement, path length) m; turn: (0, turned rad)
        self._stuck_kind = "push"

    def on_depth(self, depth_m, body: BodyPose, intrinsics: Intrinsics, min_depth_m: float, max_depth_m: float):
        world = self.own_map.integrate(depth_m, body, intrinsics, min_depth_m, max_depth_m)
        # In place, so the patch peers receive carries no drone-shaped walls either.
        self.state.erase_others_trails(world.grid, self.id)
        self.state.grid.replace_layer(self.id, world.grid)
        self._camera = CameraSpec(intrinsics, body.z, min_depth_m, max_depth_m)

    def receive(self, text: str) -> None:
        message = decode(text)
        if message.drone_id != self.id and (self.settings.sharing or isinstance(message, Detection)):
            self.state.ingest(message)

    @property
    def found(self) -> bool:
        label = self.settings.search_label
        return bool(label) and bool(self.state.detections.found(label, min_confidence=0.0))

    def report_detection(self, label: str, x: float, y: float, z: float, confidence: float, now_s: float):
        detection = Detection(self.id, now_s, label, x, y, z, confidence)
        self.state.detections.add(detection)
        self._send(detection)

    def tick(self, body: BodyPose, now_s: float, dt: float) -> Tuple[VelocityCommand, List[str]]:
        self._now = now_s
        self.state.mark_trail(self.id, body.x, body.y)
        self.state.mark_flown(body.x, body.y)
        self._share(body, now_s)
        vz = self._hold_altitude(body.z)
        if self.found:
            self._set_mode("found", now_s)
            return VelocityCommand(vz=vz), self._flush()
        if self._camera is None or abs(body.z - self.settings.flight_altitude_m) > self.settings.altitude_tolerance_m:
            self._set_mode("climbing" if self._camera is not None else "mapping", now_s)
            return VelocityCommand(vz=vz), self._flush()
        if self._turned_rad < self.settings.look_around_rad:
            # One full turn at altitude maps the surroundings before the first plan.
            self._turned_rad += self.settings.max_yaw_rate * dt
            self._set_mode("looking_around", now_s)
            return VelocityCommand(vz=vz, wz=self.settings.max_yaw_rate), self._flush()
        if now_s < self._backoff_until:
            return self._back_off(body, vz), self._flush()
        if self.target is not None and self._target_finished(body, now_s):
            # Hover first and plan next tick: SJTU holds the last cmd_vel while a plan blocks.
            self.target = None
            return VelocityCommand(vz=vz), self._flush()
        if self.target is None and now_s - self._last_plan >= self.settings.min_replan_interval_s:
            self._plan(body, now_s)
        if self.target is None:
            return VelocityCommand(vz=vz), self._flush()
        return self._fly(body, vz, dt), self._flush()

    def _plan(self, body: BodyPose, now_s: float) -> None:
        self._last_plan = now_s
        self._plans += 1
        pose = AgentPose(body.x, body.y, 0.0, body.yaw, 0.0)
        claims = self.state.claims
        prefer_global = self._in_place >= self.settings.max_in_place_targets
        grid, prior = self.state.planning_grid(), self.settings.prior
        scale = prior_scale(grid, attractors(self.state.detections, prior), prior) if prior.active else None
        result = self.step.plan(grid, pose, self._camera, self.own_map.settings.band_top_m,
                                claims.claimed(now_s), claims.peer_rejected(now_s), self._plans, prefer_global,
                                avoid=self._peer_positions(now_s), flown=self.state.flown,
                                edge_band_m=self._edge_band_m(), explore_box=self.own_map.settings.explore_box,
                                prior_scale=scale)
        if result.target is None:
            waiting = result.status == "exhausted" and claims.peer_intents(now_s)
            self._set_mode("waiting" if waiting else result.status, now_s)
            return
        in_place = math.dist((body.x, body.y), result.target.xy) <= self.settings.arrival_m
        self._in_place = self._in_place + 1 if in_place else 0
        self.target, self._target_since = result.target, now_s
        # A fresh plan starts at the drone. Re-anchoring by straight-line distance cut detours around
        # walls down to the leg behind the wall (run 20261215_134047: d1 pushed into one for 5 min).
        self.follower.set_path([Pose2D(x, y) for x, y in result.target.path], None)
        self.intent = Intent(self.id, now_s, result.target.xy[0], result.target.xy[1], result.target.yaw,
                             tuple(result.target.path))
        self._send(self.intent)
        self._set_mode(result.status, now_s)

    def _edge_band_m(self) -> float:
        """Before the first depth frame nothing has been skipped at the edge, so there is no band."""
        return 0.0 if self._camera is None else self._camera.max_depth_m + EDGE_SLACK_M

    def _target_finished(self, body: BodyPose, now_s: float) -> bool:
        target = self.target
        if self.settings.sharing and self.state.claims.must_yield(self.intent, now_s):
            return True
        if self._stuck(now_s):
            self.stuck_events += 1
            self.stuck_log.append(self._stuck_record(body, target, now_s))
            self.own_map.mark_blocked(body, self._push_heading, self.settings.blocked_ahead_m)
            self._block_repeated_push(body)
            # Replanning while pressed against the block finds every way out through it.
            self._backoff_until = now_s + self.settings.backoff_s
            self.step.retire(target, rejected=True)
            self._send(FailedViewpoint(self.id, now_s, target.xy[0], target.xy[1], target.yaw))
            return True
        if now_s - self._target_since > self.settings.target_timeout_s or not self._route_safe(target):
            self.step.retire(target, rejected=True)
            self._send(FailedViewpoint(self.id, now_s, target.xy[0], target.xy[1], target.yaw))
            return True
        arrived = math.dist((body.x, body.y), target.xy) <= self.settings.arrival_m
        facing = abs(normalize_angle(target.yaw - body.yaw)) <= self.settings.facing_tolerance_rad
        if arrived and facing:
            self.step.retire(target, rejected=False)
            return True
        return False

    def _block_repeated_push(self, body: BodyPose) -> None:
        nearby = sum(math.dist((body.x, body.y), (r["x"], r["y"])) <= self.settings.repeat_stuck_radius_m
                     for r in self.stuck_log)
        if nearby >= self.settings.repeat_stuck_count:
            reach = self.settings.blocked_region_radius_m
            centre = (body.x + reach * math.cos(self._push_heading), body.y + reach * math.sin(self._push_heading))
            self.step.block_region(centre, reach)

    def _stuck_record(self, body: BodyPose, target: Target, now_s: float) -> dict:
        """Where it stuck and what its map showed ahead, to tell an unseen side from a missed obstacle."""
        world = self.state.planning_grid()
        ahead = []
        for distance_m in (0.2, 0.4, 0.6):
            x = body.x + distance_m * math.cos(self._push_heading)
            y = body.y + distance_m * math.sin(self._push_heading)
            gx, gy = world.world_to_grid(x, y)
            ahead.append(int(world.grid[gy, gx]) if world.in_bounds(gx, gy) else None)
        return {"kind": self._stuck_kind, "t": round(now_s, 2), "x": round(body.x, 2), "y": round(body.y, 2), "z": round(body.z, 2),
                "yaw": round(body.yaw, 3), "push_heading": round(self._push_heading, 3),
                "push_off_camera_rad": round(normalize_angle(self._push_heading - body.yaw), 3),
                "target": [round(target.xy[0], 2), round(target.xy[1], 2), target.source],
                "map_ahead_0.2_0.4_0.6m": ahead,
                "window_net_m": self._stuck_window[0], "window_path_m": self._stuck_window[1]}

    def _peer_positions(self, now_s: float) -> List[Tuple[float, float]]:
        """Where peers are now; a report older than PEER_POSE_TTL_S says nothing about now."""
        return [(p.x, p.y) for p in self.state.poses.values()
                if p.drone_id != self.id and now_s - p.stamp_s <= PEER_POSE_TTL_S]

    def _route_safe(self, target: Target) -> bool:
        world = self.state.planning_grid()
        occupied = world.values.occupied
        for x, y in target.path:
            gx, gy = world.world_to_grid(x, y)
            if world.in_bounds(gx, gy) and world.grid[gy, gx] == occupied:
                return False
        return True

    def _fly(self, body: BodyPose, vz: float, dt: float) -> VelocityCommand:
        if math.dist((body.x, body.y), self.target.xy) <= self.settings.arrival_m:
            self._push.clear()
            error = normalize_angle(self.target.yaw - body.yaw)
            wz = max(-self.settings.max_yaw_rate, min(self.settings.max_yaw_rate, self.settings.turn_gain * error))
            self._track_motion(body, 0.0, 0.0, wz)
            return VelocityCommand(vz=vz, wz=wz)
        command = self.follower.step(Pose2D(body.x, body.y, body.yaw), dt).command
        self._track_motion(body, command.x, command.y, command.yaw_rate)
        return VelocityCommand(command.x, command.y, vz, command.yaw_rate)

    def _back_off(self, body: BodyPose, vz: float) -> VelocityCommand:
        """Retreat opposite the blocked push, in the body frame SJTU's cmd_vel takes."""
        away = self._push_heading + math.pi - body.yaw
        speed = self.settings.backoff_speed_mps
        return VelocityCommand(speed * math.cos(away), speed * math.sin(away), vz, 0.0)

    def _track_motion(self, body: BodyPose, vx: float, vy: float, wz: float) -> None:
        if math.hypot(vx, vy) >= 0.1:
            self._turn.clear()
            self._push_heading = body.yaw + math.atan2(vy, vx)
            self._push.append((self._now, body.x, body.y))
            return
        self._push.clear()   # turning in place is not pushing; _push_heading keeps the last push
        if abs(wz) >= 0.2:
            self._turn.append((self._now, body.yaw, wz))
        else:
            self._turn.clear()

    def _stuck(self, now_s: float) -> bool:
        return self._push_stuck(now_s) or self._turn_stuck(now_s)

    def _turn_stuck(self, now_s: float) -> bool:
        """Turned in place for a whole window and the heading barely moved: something holds the body."""
        window = [s for s in self._turn if now_s - s[0] <= self.settings.stuck_window_s]
        self._turn = window
        if not window or now_s - window[0][0] < 0.9 * self.settings.stuck_window_s:
            return False
        commanded = sum(abs(a[2]) * (b[0] - a[0]) for a, b in zip(window, window[1:]))
        turned = sum(abs(normalize_angle(b[1] - a[1])) for a, b in zip(window, window[1:]))
        if commanded < self.settings.stuck_turn_min_rad or turned >= self.settings.stuck_turn_fraction * commanded:
            return False
        self._stuck_window = (0.0, round(turned, 3))
        self._stuck_kind = "turn"
        self._turn.clear()
        return True

    def _push_stuck(self, now_s: float) -> bool:
        """Pushed for a whole window and moved less than stuck_min_progress_m."""
        window = [p for p in self._push if now_s - p[0] <= self.settings.stuck_window_s]
        self._push = window
        if not window or now_s - window[0][0] < 0.9 * self.settings.stuck_window_s:
            return False
        progress = math.dist(window[0][1:], window[-1][1:])
        if progress >= self.settings.stuck_min_progress_m:
            return False
        # A long path with no net progress is oscillation, not a body against an obstacle.
        self._stuck_kind = "push"
        self._stuck_window = (round(progress, 3),
                              round(sum(math.dist(a[1:], b[1:]) for a, b in zip(window, window[1:])), 3))
        self._push.clear()
        return True

    def _hold_altitude(self, z: float) -> float:
        climb = self.settings.altitude_gain * (self.settings.flight_altitude_m - z)
        return max(-self.settings.max_climb_mps, min(self.settings.max_climb_mps, climb))

    def _share(self, body: BodyPose, now_s: float) -> None:
        if self._due("capabilities", self.settings.capabilities_period_s, now_s):
            self._send(self.capabilities)
        if self._due("pose", self.settings.pose_period_s, now_s):
            self._send(PoseReport(self.id, now_s, body.x, body.y, body.z, body.yaw))
        if self._due("map", self.settings.map_period_s, now_s):
            patch = self.own_map.patch(now_s)
            if patch is not None:
                self._send(patch)

    def _due(self, key: str, period_s: float, now_s: float) -> bool:
        if now_s - self._last_sent[key] < period_s:
            return False
        self._last_sent[key] = now_s
        return True

    def _set_mode(self, mode: str, now_s: float) -> None:
        if mode != self.mode:
            self.mode = mode
            self._send(Status(self.id, now_s, mode, stuck=mode in ("start_not_safe", "planning_capacity")))

    def _send(self, message) -> None:
        if self.settings.sharing or isinstance(message, Detection):
            self._outbox.append(encode(message))

    def _flush(self) -> List[str]:
        out, self._outbox = self._outbox, []
        return out
