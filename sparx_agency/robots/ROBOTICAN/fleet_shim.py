"""What makes a Sphera Rooster look like an SJTU drone to falcon_fleet_node: pure functions, no ROS.

Axis signs follow the Rooster FCU, where positive y and positive r both mean right. REP 103 has positive
linear.y and angular.z meaning left, so both are negated (checked again in Sphera, 2026-12-19).

The stick response is far from linear: half deflection is 0.2 m/s, full is about 1.7 m/s. So speeds map to
axes through response curves measured on R1 in Sphera (2026-12-19, ~/falcon_fleet_runs/weekend_1218/
sphera_calib): steady GT speed after 1.5 s of a held deflection, forward/back/sideways averaged.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

LANDED, FLYING = 0, 1   # the SJTU /state values falcon_fleet_node reads


Curve = Tuple[Tuple[float, float], ...]   # (deflection, rate) pairs, both increasing from (0, 0)


@dataclass(frozen=True)
class AxisResponse:
    linear_mps: Curve = ((0, 0.0), (250, 0.015), (375, 0.09), (500, 0.20), (625, 0.39), (750, 0.83),
                         (875, 1.23), (1000, 1.70))
    yaw_radps: Curve = ((0, 0.0), (250, 0.18), (375, 0.36), (500, 0.59), (625, 0.91), (750, 1.32),
                        (1000, 2.57))
    yaw_axis_step_per_s: float = 2500.0   # PX4's yaw-rate loop has no D term; a step command makes it ring


def deflection_for(rate: float, curve: Curve) -> float:
    """Signed axis value that gives `rate`; beyond the curve's top it saturates there."""
    axes, rates = zip(*curve)
    return math.copysign(float(np.interp(abs(rate), rates, axes)), rate)


def twist_to_axes(vx: float, vy: float, wz: float, response: AxisResponse, previous_r: float,
                  dt_s: float) -> Dict[str, float]:
    """cmd_nav "move" axes for a body-frame velocity (m/s, rad/s); r is slew-limited from previous_r."""
    target_r = deflection_for(-wz, response.yaw_radps)
    max_step = response.yaw_axis_step_per_s * dt_s
    r = previous_r + max(-max_step, min(max_step, target_r - previous_r))
    return {"x": round(deflection_for(vx, response.linear_mps), 1),
            "y": round(deflection_for(-vy, response.linear_mps), 1),
            "r": round(r, 1)}


def climb_rate(ranger_m: Optional[float], target_m: float, gain_per_s: float, limit_mps: float) -> float:
    """Up speed (m/s) toward the target height above the surface below; 0 without a ranger reading."""
    if ranger_m is None:
        return 0.0
    return max(-limit_mps, min(limit_mps, gain_per_s * (target_m - ranger_m)))


def flight_state(status_json: Optional[str], z_m: Optional[float], airborne_min_z_m: float = 0.5) -> int:
    """FLYING once the command unit reports airborne and the drone is above the floor; LANDED otherwise."""
    if status_json is None or z_m is None:
        return LANDED
    status = json.loads(status_json)
    return FLYING if status.get("airborne") and z_m > airborne_min_z_m else LANDED


def move_command(axes: Dict[str, float]) -> str:
    return json.dumps({"action": "move", "axes": axes})


def is_stale(last_s: Optional[float], now_s: float, timeout_s: float) -> bool:
    return last_s is None or now_s - last_s > timeout_s


@dataclass(frozen=True)
class Pinhole:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def resized(self, width: int, height: int) -> "Pinhole":
        sx, sy = width / self.width, height / self.height
        return Pinhole(width, height, self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy)


def pinhole_from_calib(calib: dict) -> Pinhole:
    """A ROBOTICAN camera calibration yaml (image_width, image_height, fx, fy, cx, cy)."""
    return Pinhole(int(calib["image_width"]), int(calib["image_height"]), float(calib["fx"]), float(calib["fy"]),
                   float(calib["cx"]), float(calib["cy"]))


def snap_floor(depth_m: np.ndarray, cam: Pinhole, camera_height_m: float, margin_m: float) -> np.ndarray:
    """Depth with every point under margin_m above the floor moved onto the floor plane (level camera).

    DA3's floor is off by ~0.17 m rms in Sphera, past the fleet map's 0.15 m floor band: unsnapped, it maps as wall.
    """
    rows = np.arange(depth_m.shape[0], dtype=np.float32)[:, None] - cam.cy
    drop_m = rows * depth_m / cam.fy
    floor_depth_m = np.where(rows > 0, camera_height_m * cam.fy / np.maximum(rows, 1e-6), np.inf)
    near_floor = (rows > 0) & (camera_height_m - drop_m < margin_m)
    return np.where(near_floor, floor_depth_m, depth_m).astype(np.float32)
