"""Where the target is likely to be, as a discount on how far a frontier is.

A landmark associated with the target (a crate for an armed man, a van for a civilian) is reported as a
Detection labelled "landmark:<type>", so every drone hears it in every sharing arm. Frontiers within
radius_m of a sighted landmark count as `discount` times as far when a drone picks where to relocate.
The association is by type, not position: a decoy of the same type attracts as well.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from sparx_agency.core.planning.environment import OccupancyGrid2D
from sparx_agency.core.planning.exploration.fleet.detections import DetectionBoard

Point = Tuple[float, float]
LANDMARK_PREFIX = "landmark:"


@dataclass(frozen=True)
class PriorSettings:
    labels: Tuple[str, ...] = ()   # landmark types that point to the target; empty means no prior
    discount: float = 0.3
    # 10 m beat 15 and 25 in the 29.12 sweep: a wider disc spreads the pull over too many frontiers.
    radius_m: float = 10.0

    def __post_init__(self):
        if not 0 < self.discount <= 1:
            raise ValueError("prior discount must be in (0, 1]")
        if not (math.isfinite(self.radius_m) and self.radius_m > 0):
            raise ValueError("prior radius_m must be positive and finite")

    @property
    def active(self) -> bool:
        return bool(self.labels)


def landmark_label(landmark_type: str) -> str:
    if not landmark_type:
        raise ValueError("a landmark needs a type")
    return LANDMARK_PREFIX + landmark_type


def attractors(board: DetectionBoard, settings: PriorSettings) -> List[Point]:
    wanted = {landmark_label(t) for t in settings.labels}
    return [(o.x, o.y) for o in board.objects if o.label in wanted]


def prior_scale(world: OccupancyGrid2D, points: Sequence[Point], settings: PriorSettings) -> Optional[np.ndarray]:
    """Per-cell multiplier on path distance: discount near any sighted landmark, 1 elsewhere; None without any."""
    if not points:
        return None
    yy, xx = np.ogrid[:world.grid.shape[0], :world.grid.shape[1]]
    radius_cells = settings.radius_m / world.resolution
    near = np.zeros(world.grid.shape, bool)
    for x, y in points:
        gx, gy = world.world_to_grid(x, y)
        near |= (xx - gx) ** 2 + (yy - gy) ** 2 <= radius_cells ** 2
    return np.where(near, settings.discount, 1.0)
