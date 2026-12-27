"""A fleet's 3D voxel map built offline from logged depth, for the run video.

The camera model matches OwnMap: level, `forward_offset_m` ahead of the body, at body.z
above the floor; depth is along the optical axis (x right, y down, z forward).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple

import numpy as np

from sparx_agency.core.planning.exploration.fleet.own_map import BodyPose


@dataclass(frozen=True)
class DepthCamera:
    fx: float
    fy: float
    cx: float
    cy: float
    forward_offset_m: float = 0.2

    def decimated(self, step: int) -> "DepthCamera":
        """The same camera seen through depth[::step, ::step]."""
        return DepthCamera(self.fx / step, self.fy / step, self.cx / step, self.cy / step, self.forward_offset_m)


def depth_to_world(depth_m: np.ndarray, body: BodyPose, camera: DepthCamera, max_range_m: float) -> np.ndarray:
    """(N, 3) world points, z up from the floor, for every finite depth in (0, max_range_m]."""
    rows, cols = np.nonzero(np.isfinite(depth_m) & (depth_m > 0) & (depth_m <= max_range_m))
    forward = depth_m[rows, cols].astype(np.float64)
    right = (cols - camera.cx) / camera.fx * forward
    down = (rows - camera.cy) / camera.fy * forward
    cos_yaw, sin_yaw = math.cos(body.yaw), math.sin(body.yaw)
    ahead = forward + camera.forward_offset_m
    x = body.x + ahead * cos_yaw + right * sin_yaw
    y = body.y + ahead * sin_yaw - right * cos_yaw
    return np.column_stack([x, y, body.z - down])


class VoxelMap:
    """Occupied voxels with the time each was first confirmed and the drone that confirmed it.

    A voxel counts once `min_hits` frames have put a point in it; that filters single-frame noise."""

    def __init__(self, resolution_m: float, min_hits: int = 2):
        if resolution_m <= 0 or min_hits < 1:
            raise ValueError("resolution_m must be positive and min_hits at least 1")
        self.resolution_m = resolution_m
        self.min_hits = min_hits
        self._hits = {}
        self._first = {}

    def add(self, points: np.ndarray, drone_index: int, t_s: float) -> None:
        for key in {tuple(k) for k in np.floor(points / self.resolution_m).astype(np.int64)}:
            hits = self._hits.get(key, 0) + 1
            self._hits[key] = hits
            if hits == self.min_hits:
                self._first[key] = (t_s, drone_index)

    def confirmed(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(centres (N, 3), first-confirmed times (N,), drone indices (N,))."""
        if not self._first:
            return np.zeros((0, 3)), np.zeros(0), np.zeros(0, int)
        keys = np.array(list(self._first.keys()), dtype=np.float64)
        first = np.array(list(self._first.values()))
        return (keys + 0.5) * self.resolution_m, first[:, 0], first[:, 1].astype(int)
