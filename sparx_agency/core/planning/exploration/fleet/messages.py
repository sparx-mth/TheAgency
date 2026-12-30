"""Compact, platform-neutral messages drones exchange; never images or video.

All positions are metres in the shared world frame (Sphera ground truth is
global, so every drone already reports in it); yaw is radians, CCW from +x.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple

import numpy as np

FREE, OCCUPIED, UNKNOWN = 0, 100, -1
TERNARY_VALUES = (FREE, OCCUPIED, UNKNOWN)


def _require_id(drone_id: str) -> None:
    if not isinstance(drone_id, str) or not drone_id:
        raise ValueError("drone_id must be a non-empty string")


def _require_finite(**values: float) -> None:
    for name, value in values.items():
        if isinstance(value, bool) or not math.isfinite(value):
            raise ValueError("%s must be finite, got %r" % (name, value))


def _require_positive(**values: float) -> None:
    _require_finite(**values)
    for name, value in values.items():
        if value <= 0:
            raise ValueError("%s must be positive, got %r" % (name, value))


@dataclass(frozen=True)
class Capabilities:
    """What a drone can do, so peers can allocate work to suit it."""
    drone_id: str
    platform: str
    camera_hfov_rad: float
    camera_range_m: float
    flight_height_m: float
    max_speed_mps: float
    body_radius_m: float

    def __post_init__(self):
        _require_id(self.drone_id)
        if not self.platform:
            raise ValueError("platform must be named")
        _require_positive(camera_hfov_rad=self.camera_hfov_rad, camera_range_m=self.camera_range_m,
                          flight_height_m=self.flight_height_m, max_speed_mps=self.max_speed_mps,
                          body_radius_m=self.body_radius_m)
        if self.camera_hfov_rad >= math.pi:
            raise ValueError("camera_hfov_rad must be below pi")


@dataclass(frozen=True)
class PoseReport:
    drone_id: str
    stamp_s: float
    x: float
    y: float
    z: float
    yaw: float

    def __post_init__(self):
        _require_id(self.drone_id)
        _require_finite(stamp_s=self.stamp_s, x=self.x, y=self.y, z=self.z, yaw=self.yaw)


@dataclass(frozen=True)
class GridPatch:
    """The sender's own latest view of a rectangle; resending one is harmless.

    `origin_cell` is the (gx, gy) of cells[0, 0] in the shared grid.
    """
    drone_id: str
    stamp_s: float
    resolution: float
    origin_cell: Tuple[int, int]
    cells: np.ndarray

    def __post_init__(self):
        _require_id(self.drone_id)
        _require_finite(stamp_s=self.stamp_s)
        _require_positive(resolution=self.resolution)
        if self.cells.ndim != 2 or self.cells.size == 0:
            raise ValueError("cells must be a non-empty 2D array")
        if not np.isin(self.cells, TERNARY_VALUES).all():
            raise ValueError("cells must only hold FREE, OCCUPIED or UNKNOWN")
        if any(isinstance(c, bool) or not isinstance(c, (int, np.integer)) for c in self.origin_cell):
            raise ValueError("origin_cell must be two integers")


@dataclass(frozen=True)
class Intent:
    """The viewpoint a drone has committed to fly to next."""
    drone_id: str
    stamp_s: float
    x: float
    y: float
    yaw: float
    route: Tuple[Tuple[float, float], ...] = ()

    def __post_init__(self):
        _require_id(self.drone_id)
        _require_finite(stamp_s=self.stamp_s, x=self.x, y=self.y, yaw=self.yaw)


@dataclass(frozen=True)
class FailedViewpoint:
    """A viewpoint the sender could not reach or found useless."""
    drone_id: str
    stamp_s: float
    x: float
    y: float
    yaw: float

    def __post_init__(self):
        _require_id(self.drone_id)
        _require_finite(stamp_s=self.stamp_s, x=self.x, y=self.y, yaw=self.yaw)


@dataclass(frozen=True)
class Detection:
    drone_id: str
    stamp_s: float
    label: str
    x: float
    y: float
    z: float
    confidence: float

    def __post_init__(self):
        _require_id(self.drone_id)
        if not self.label:
            raise ValueError("label must be named")
        _require_finite(stamp_s=self.stamp_s, x=self.x, y=self.y, z=self.z)
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1], got %r" % self.confidence)


@dataclass(frozen=True)
class RegionDone:
    """A room or region the sender has finished searching."""
    drone_id: str
    stamp_s: float
    region_id: str

    def __post_init__(self):
        _require_id(self.drone_id)
        _require_finite(stamp_s=self.stamp_s)
        if not self.region_id:
            raise ValueError("region_id must be named")


@dataclass(frozen=True)
class Status:
    drone_id: str
    stamp_s: float
    mode: str
    stuck: bool = False

    def __post_init__(self):
        _require_id(self.drone_id)
        _require_finite(stamp_s=self.stamp_s)
        if not self.mode:
            raise ValueError("mode must be named")
