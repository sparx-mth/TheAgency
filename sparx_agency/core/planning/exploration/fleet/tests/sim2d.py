"""A toy 2.5D world for fleet tests: full-height walls on a grid, a floor at z = 0,
a ray-cast depth camera and a kinematic drone that obeys body-frame velocities."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from sparx_agency.core.common.types import Intrinsics
from sparx_agency.core.planning.exploration.fleet.own_map import BodyPose

RES = 0.1
SIDE = 32
FOV = 1.3098   # SJTU front depth camera, square image
INTRINSICS = Intrinsics(SIDE, SIDE, (SIDE / 2) / math.tan(FOV / 2), (SIDE / 2) / math.tan(FOV / 2),
                        SIDE / 2, SIDE / 2)
MAX_DEPTH = 8.0


def two_room_building() -> np.ndarray:
    """14 m x 8 m, outer walls, a dividing wall at x = 7 m with a 1.4 m door, two pillars."""
    walls = np.zeros((80, 140), bool)
    walls[:2, :] = walls[-2:, :] = walls[:, :2] = walls[:, -2:] = True
    walls[:, 69:71] = True
    walls[33:47, 69:71] = False
    walls[18:24, 30:36] = True
    walls[56:62, 100:106] = True
    return walls


def render_depth(walls: np.ndarray, body: BodyPose, camera_forward_m: float = 0.2) -> np.ndarray:
    """Optical-z depth; +inf where nothing is hit within MAX_DEPTH."""
    k = INTRINSICS
    u, v = np.meshgrid(np.arange(k.width) + 0.5, np.arange(k.height) + 0.5)
    right, down = (u - k.cx) / k.fx, (v - k.cy) / k.fy
    c, s = math.cos(body.yaw), math.sin(body.yaw)
    # forward (c, s) plus optical right, which is world (s, -c); optical down is world -z
    dx = c + right * s
    dy = s - right * c
    dz = -down
    origin = (body.x + camera_forward_m * c, body.y + camera_forward_m * s, body.z)
    depth = np.full(u.shape, np.inf, np.float32)
    alive = np.ones(u.shape, bool)
    for depth_s in np.arange(0.1, MAX_DEPTH, 0.04):
        x, y, z = origin[0] + depth_s * dx, origin[1] + depth_s * dy, origin[2] + depth_s * dz
        gx, gy = np.floor(x / RES).astype(int), np.floor(y / RES).astype(int)
        inside = (gx >= 0) & (gy >= 0) & (gx < walls.shape[1]) & (gy < walls.shape[0])
        wall = np.zeros(u.shape, bool)
        wall[inside] = walls[gy[inside], gx[inside]]
        hit = alive & (wall | (z <= 0.0) | ~inside)
        depth[hit] = depth_s
        alive &= ~hit
        if not alive.any():
            break
    return depth


@dataclass
class KinematicDrone:
    pose: BodyPose

    def apply(self, vx: float, vy: float, vz: float, wz: float, dt: float) -> None:
        p = self.pose
        c, s = math.cos(p.yaw), math.sin(p.yaw)
        self.pose = BodyPose(p.x + (vx * c - vy * s) * dt, p.y + (vx * s + vy * c) * dt,
                             p.z + vz * dt, p.yaw + wz * dt)

    def inside_wall(self, walls: np.ndarray) -> bool:
        gx, gy = int(self.pose.x / RES), int(self.pose.y / RES)
        return bool(walls[gy, gx])
