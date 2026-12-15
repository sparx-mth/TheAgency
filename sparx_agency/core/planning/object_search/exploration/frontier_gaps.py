"""Bounded unknown behind a frontier, ported from exp/micro-frontier-pruning (e58dfe53).

Probe the inventory's standing cells on the ordinary observed grid, not the
sight overlay. A wall-length boundary can hide only a narrow slit. Conversely
even a small doorway leading to deep unknown must remain a candidate.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt

from sparx_agency.core.common.label_match import normalize_label


DEPTH_M = 0.70
PROBE_M = 2.50
OFFSETS = tuple(math.radians(deg) for deg in (-45, -22.5, 0, 22.5, 45))
# Minimum footprint dimensions from the original probe, including detector aliases.
MIN_DIM_M = {"bed": .90, "sofa": .80, "couch": .80, "chair": .40, "toilet": .38,
             "potted plant": .25, "plant": .25, "television": .10, "tv": .10, "tv monitor": .10}


def required_depth_m(target):
    """Raise the threshold only if even the smallest accepted target needs more space."""
    labels = (target.query, target.category, *target.accept_labels)
    names = {normalize_label(name) for name in labels}
    return max(DEPTH_M, min((MIN_DIM_M[n] for n in names if n in MIN_DIM_M), default=DEPTH_M))


def unknown_heading(world, cell: Tuple[int, int], radius_cells: int = 6) -> Optional[float]:
    """Direction from the nearby free-floor centroid to the unknown centroid.

    The mean direction to unknown alone can point back along the hallway
    when the frontier has unknown on several sides. Shared with room openings.
    """
    gx, gy = int(cell[0]), int(cell[1])
    h, w = world.grid.shape
    x0, x1 = max(0, gx - radius_cells), min(w, gx + radius_cells + 1)
    y0, y1 = max(0, gy - radius_cells), min(h, gy + radius_cells + 1)
    window = world.grid[y0:y1, x0:x1]
    unknown_ys, unknown_xs = np.nonzero(window == world.values.unknown)
    free_ys, free_xs = np.nonzero(window == world.values.free)
    if not len(unknown_xs) or not len(free_xs):
        return None
    dx = float(np.mean(unknown_xs) - np.mean(free_xs))
    dy = float(np.mean(unknown_ys) - np.mean(free_ys))
    if math.hypot(dx, dy) < 1e-6:
        return None
    return math.atan2(dy, dx)


@dataclass(frozen=True)
class GapProbe:
    depth_m: float
    width_m: float
    deep_rays: int
    cells: Tuple[Tuple[int, int], ...]

    def is_gap(self, scale_m):
        return self.deep_rays == 0 and (self.depth_m < scale_m or self.width_m < scale_m)


def _band_width_m(world, cells):
    """Twice the largest inscribed radius along the rays, computed on a padded local crop."""
    xs, ys = np.asarray(tuple(cells), dtype=np.intp).T
    pad = math.ceil(PROBE_M / world.resolution)
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    window = world.grid[y0:ys.max() + pad + 1, x0:xs.max() + pad + 1]
    distances = np.asarray(distance_transform_edt(window == world.values.unknown))
    return 2 * world.resolution * float(distances[ys - y0, xs - x0].max())


def probe_gap(world, cell) -> Optional[GapProbe]:
    """March in half-cell steps; measure the first run of unknown on each ray.

    A standing cell can be snapped back onto known floor. A ray that never
    enters unknown provides no evidence. A ray still in unknown at the
    probe limit vetoes pruning, even if the band is very thin.
    """
    heading = unknown_heading(world, cell)
    if heading is None:
        return None
    grid, unknown = world.grid, world.values.unknown
    h, w = grid.shape
    step_m = world.resolution * .5
    limit = math.ceil(PROBE_M / step_m)
    crossed, deepest, deep = set(), 0.0, 0
    for offset in OFFSETS:
        angle = heading + offset
        dx, dy = math.cos(angle) * .5, math.sin(angle) * .5
        x, y = cell[0] + .5, cell[1] + .5
        run = 0.0
        for _ in range(limit):
            x += dx
            y += dy
            gx, gy = math.floor(x), math.floor(y)
            if not (0 <= gx < w and 0 <= gy < h):
                break
            if grid[gy, gx] == unknown:
                crossed.add((gx, gy))
                run += step_m
            elif run:
                break
        else:
            if run:
                deep += 1
                run = PROBE_M
        deepest = max(deepest, run)
    if not crossed:
        return None
    return GapProbe(deepest, _band_width_m(world, crossed), deep, tuple(sorted(crossed)))


class FrontierGaps:
    """Episode counters survive search resets; only this action's verdicts affect demotion."""

    def __init__(self, target):
        self.scale_m = required_depth_m(target)
        self.audit = None  # An optional action-local sink, never consulted for navigation.
        self.stats = dict(probed=0, gaps=0, macro_gaps=0, cells_settled=0, no_heading=0)

    def probe(self, world, goals, sight):
        """Classify before spatial merging. Settle only unknown cells sampled by gap rays."""
        gaps, cells = {}, set()
        for goal in goals:
            result = probe_gap(world, goal.cell)
            prune = result is not None and result.is_gap(self.scale_m)
            if self.audit is not None:
                entry = dict(cell=list(map(int, goal.cell)), threshold_m=float(self.scale_m),
                             prune=bool(prune), reason='no_heading_or_unknown')
                if result is not None:
                    entry.update(depth_m=float(result.depth_m), width_m=float(result.width_m),
                                 deep_rays=int(result.deep_rays), reason='deep_ray' if result.deep_rays
                                 else 'shallow' if result.depth_m < self.scale_m
                                 else 'narrow' if result.width_m < self.scale_m else 'sufficient_space')
                self.audit.append(entry)
            if result is None:
                self.stats['no_heading'] += 1
                continue
            self.stats['probed'] += 1
            if prune:
                self.stats['gaps'] += 1
                self.stats['macro_gaps'] += int(not result.is_gap(DEPTH_M))
                gaps[goal.cell] = result
                cells.update(result.cells)
        if cells:
            self.stats['cells_settled'] += sight.settle_gaps(world, cells)
        return gaps
