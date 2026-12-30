"""Ground-truth object sighting for search runs: a stand-in for a detector, so time-to-find measures the
search and not the detector. The target counts as seen when it is inside the camera's horizontal field of
view, within range, and the straight line from the camera to it is clear of the world's geometry.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Tuple

from sparx_agency.core.common.types import normalize_angle

Point3 = Tuple[float, float, float]


@dataclass(frozen=True)
class SearchTarget:
    label: str
    x: float
    y: float
    z: float

    def __post_init__(self):
        if not self.label:
            raise ValueError("a search target needs a label")
        if not all(math.isfinite(v) for v in (self.x, self.y, self.z)):
            raise ValueError("search target position must be finite")


class GtSighting:

    def __init__(self, target: SearchTarget, hfov_rad: float, min_range_m: float, max_range_m: float,
                 line_clear: Callable[[Point3, Point3], bool]):
        if not 0 < hfov_rad <= 2 * math.pi:
            raise ValueError("hfov_rad must be in (0, 2 pi]")
        if not 0 <= min_range_m < max_range_m:
            raise ValueError("need 0 <= min_range_m < max_range_m")
        self.target = target
        self.half_fov = hfov_rad / 2
        self.min_range_m = min_range_m
        self.max_range_m = max_range_m
        self.line_clear = line_clear

    def in_view(self, camera: Point3, yaw: float) -> bool:
        """In the horizontal field of view and range; elevation is ignored, the camera sees the floor from 1 m."""
        dx, dy = self.target.x - camera[0], self.target.y - camera[1]
        if not self.min_range_m <= math.hypot(dx, dy) <= self.max_range_m:
            return False
        return abs(normalize_angle(math.atan2(dy, dx) - yaw)) <= self.half_fov

    def sees(self, camera: Point3, yaw: float) -> bool:
        t = self.target
        return self.in_view(camera, yaw) and self.line_clear(camera, (t.x, t.y, t.z))
