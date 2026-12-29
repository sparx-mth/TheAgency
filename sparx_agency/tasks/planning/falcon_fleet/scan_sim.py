"""The world of the headless scan simulator: Sphera's geometry from a Voxel Mapper scan, no ROS, no Sphera.

Depth is ray cast through the scan the way rooster_scan_depth_node does it, the target is seen the way
falcon_fleet_node's ground-truth sighting sees it, and a drone moves like a Rooster under the fleet shim:
translation reaches the commanded speed with a lag, yaw turns at a fraction of the commanded rate, and a move
into the scan's geometry is refused, which is how a drone gets stuck against a wall.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Tuple

import numpy as np

from sparx_agency.core.common.types import Intrinsics
from sparx_agency.core.planning.exploration.fleet.explorer import VelocityCommand
from sparx_agency.core.planning.exploration.fleet.gt_sighting import GtSighting, SearchTarget
from sparx_agency.core.planning.exploration.fleet.own_map import BodyPose
from sparx_agency.core.planning.exploration.fleet.search_prior import landmark_label
from sparx_agency.robots.ROBOTICAN import scan_depth
from sparx_agency.robots.ROBOTICAN.fleet_shim import Pinhole, snap_floor
from sparx_agency.tasks.planning.falcon_fleet.config import FleetConfig
from sparx_agency.tasks.planning.falcon_fleet.sphera_zones import ZoneObject

LANDMARK_RANGE_M = 15.0
LANDMARK_CENTRE_Z_M = 1.0
LANDMARK_MARGIN_M = 3.0   # a vehicle's own voxels would block the line to its centre


@dataclass(frozen=True)
class DroneResponse:
    """Measured on the 28.12 streets logs: a held command reaches 0.95 of its speed and 0.98 of its yaw rate."""
    translation_lag_s: float = 0.5
    speed_gain: float = 0.95
    yaw_lag_s: float = 0.5
    yaw_rate_gain: float = 0.98

    def __post_init__(self):
        if min(self.translation_lag_s, self.yaw_lag_s) < 0 or not 0 < self.speed_gain <= 2 \
                or not 0 < self.yaw_rate_gain <= 2:
            raise ValueError("need non-negative lags and gains in (0, 2]")


@dataclass
class LaggedDrone:
    """Body-frame velocity commands, first-order lag on translation; height is held, as the command unit does."""
    pose: BodyPose
    response: DroneResponse
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0

    def apply(self, command: VelocityCommand, dt: float, world: "ScanWorld") -> float:
        """Advance dt; returns metres moved, 0 when the scan's geometry refused the move."""
        r = self.response
        move, turn = _blend(dt, r.translation_lag_s), _blend(dt, r.yaw_lag_s)
        self.vx += (r.speed_gain * command.vx - self.vx) * move
        self.vy += (r.speed_gain * command.vy - self.vy) * move
        self.wz += (r.yaw_rate_gain * command.wz - self.wz) * turn
        p = self.pose
        yaw = math.atan2(math.sin(p.yaw + self.wz * dt), math.cos(p.yaw + self.wz * dt))
        c, s = math.cos(p.yaw), math.sin(p.yaw)
        x, y = p.x + (self.vx * c - self.vy * s) * dt, p.y + (self.vx * s + self.vy * c) * dt
        if not world.free(x, y, p.z):
            self.vx = self.vy = 0.0
            self.pose = replace(p, yaw=yaw)
            return 0.0
        self.pose = BodyPose(x, y, p.z, yaw)
        return math.hypot(x - p.x, y - p.y)


def _blend(dt: float, lag_s: float) -> float:
    return 1.0 if lag_s == 0 else min(1.0, dt / lag_s)


class ScanWorld:
    """Depth and free space from one scan, for every drone of a run; positions in the GT bridge frame."""

    def __init__(self, scan: scan_depth.VoxelScan, camera: Pinhole, cfg: FleetConfig,
                 render_scale: int = 4, max_range_m: float = 10.0, floor_margin_m: float = 0.0):
        if cfg.map.stride != 1:
            raise ValueError("render at 1/render_scale and map every pixel: the config's map stride must be 1")
        self.scan = scan
        self.camera = camera.resized(camera.width // render_scale, camera.height // render_scale)
        self.intrinsics = Intrinsics(self.camera.width, self.camera.height, self.camera.fx, self.camera.fy,
                                     self.camera.cx, self.camera.cy)
        self.forward_m = cfg.map.camera_offset_forward_m
        self.floor_margin_m = floor_margin_m
        self.body_radius_m = cfg.capabilities["body_radius_m"]
        self.max_range_m = max_range_m

    def depth(self, body: BodyPose) -> np.ndarray:
        """body.z is the camera height, as the shim's odom gives it; the floor is snapped as the shim does."""
        x, y, z, yaw = scan_depth.camera_in_scan(body.x, body.y, body.z, body.yaw, self.forward_m)
        depth = scan_depth.render_depth(self.scan, self.camera, (x, y, z), yaw, self.max_range_m)
        return snap_floor(depth, self.camera, body.z, self.floor_margin_m)

    def free(self, x: float, y: float, z: float) -> bool:
        """The body fits: no occupied voxel centre within its radius at flight height, and inside the scan."""
        sx, sy, sz, _ = scan_depth.bridge_to_scan(x, y, z, 0.0)
        index = np.floor((np.array([sx, sy, sz]) - np.asarray(self.scan.corner)) / self.scan.voxel_m).astype(int)
        shape_xyz = self.scan.occupied.shape[::-1]
        if np.any(index < 0) or np.any(index >= shape_xyz):
            return False
        return bool(self.scan.clearance_m[index[2], index[1], index[0]] >= self.body_radius_m)

    def sighting(self, cfg: FleetConfig, drone_id: str) -> GtSighting:
        """As falcon_fleet_node._gt_sighting: the line stops at the target's surface plus one voxel."""
        s = cfg.search
        return self._sighting(s.search_target(), cfg.capabilities_for(drone_id).camera_hfov_rad,
                              s.min_range_m, s.max_range_m, s.radius_m + self.scan.voxel_m)

    def landmark_sighting(self, landmark: ZoneObject, cfg: FleetConfig, drone_id: str) -> GtSighting:
        """A landmark is seen farther than depth reaches: RGB, not the 4 m depth range, decides."""
        target = SearchTarget(landmark_label(landmark.type), landmark.xy[0], landmark.xy[1], LANDMARK_CENTRE_Z_M)
        return self._sighting(target, cfg.capabilities_for(drone_id).camera_hfov_rad, 0.5, LANDMARK_RANGE_M,
                              LANDMARK_MARGIN_M)

    def _sighting(self, target: SearchTarget, hfov_rad: float, min_range_m: float, max_range_m: float,
                  margin_m: float) -> GtSighting:
        def line_clear(camera, point) -> bool:
            start = scan_depth.bridge_to_scan(*camera, 0.0)[:3]
            end = scan_depth.bridge_to_scan(*point, 0.0)[:3]
            return scan_depth.segment_clear(self.scan, start, end, margin_m)

        return GtSighting(target, hfov_rad, min_range_m, max_range_m, line_clear)

    def camera_position(self, body: BodyPose) -> Tuple[float, float, float]:
        """Where falcon_fleet_node looks for the target from: the body z, forward_m ahead."""
        return (body.x + self.forward_m * math.cos(body.yaw), body.y + self.forward_m * math.sin(body.yaw), body.z)
