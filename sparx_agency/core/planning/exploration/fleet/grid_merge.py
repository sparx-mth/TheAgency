"""Merge drones' 2.5D occupancy into one grid FalconPlanner can observe.

Each drone keeps its own latest layer, so a lost or repeated patch never
double-counts evidence. A cell is occupied when at least as many drones see it
occupied as free: safety wins ties.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import numpy as np

from sparx_agency.core.planning.environment import OccupancyGrid2D, OccupancyGrid2DParams, OccupancyValues
from sparx_agency.core.planning.exploration.fleet.messages import FREE, OCCUPIED, UNKNOWN, GridPatch

TERNARY = OccupancyValues(free=FREE, occupied=OCCUPIED, unknown=UNKNOWN)


class SharedGrid:
    """Fixed shape, origin and resolution, because FrontierMemory keeps state
    between planner calls and cannot follow a grid that moves or resizes."""

    def __init__(self, shape: Tuple[int, int], params: OccupancyGrid2DParams):
        if len(shape) != 2 or min(shape) <= 0:
            raise ValueError("shape must be two positive sizes, got %r" % (shape,))
        self.shape = tuple(shape)
        self.params = params
        self._layers: Dict[str, np.ndarray] = {}

    def apply(self, patch: GridPatch) -> None:
        if not np.isclose(patch.resolution, self.params.resolution):
            raise ValueError("patch resolution %r != grid %r" % (patch.resolution, self.params.resolution))
        gx, gy = patch.origin_cell
        rows, cols = patch.cells.shape
        if gx < 0 or gy < 0 or gy + rows > self.shape[0] or gx + cols > self.shape[1]:
            raise ValueError("patch from %s at %r size %r leaves the grid" % (patch.drone_id, (gx, gy), (rows, cols)))
        layer = self._layers.setdefault(patch.drone_id, np.full(self.shape, UNKNOWN, np.int8))
        layer[gy:gy + rows, gx:gx + cols] = patch.cells

    def replace_layer(self, drone_id: str, cells: np.ndarray) -> None:
        """A drone's whole layer at once: its own live map, which it never sends to itself."""
        if cells.shape != self.shape:
            raise ValueError("layer shape %r != grid %r" % (cells.shape, self.shape))
        self._layers[drone_id] = np.asarray(cells, dtype=np.int8).copy()

    def merged(self, freed: Optional[Callable[[str], np.ndarray]] = None) -> OccupancyGrid2D:
        """freed(drone_id): cells whose OCCUPIED that drone's layer counts as FREE; the layers stay as received."""
        occupied_votes = np.zeros(self.shape, np.int16)
        free_votes = np.zeros(self.shape, np.int16)
        for drone_id, layer in self._layers.items():
            occupied = layer == OCCUPIED
            if freed is not None:
                occupied = occupied & ~freed(drone_id)
            occupied_votes += occupied
            free_votes += (layer == FREE) | ((layer == OCCUPIED) & ~occupied)
        grid = np.full(self.shape, UNKNOWN, np.int8)
        grid[free_votes > occupied_votes] = FREE
        grid[(occupied_votes > 0) & (occupied_votes >= free_votes)] = OCCUPIED
        return OccupancyGrid2D(grid, self.params, values=TERNARY)

    def sources(self) -> Tuple[str, ...]:
        return tuple(sorted(self._layers))


def changed_patch(drone_id: str, stamp_s: float, resolution: float,
                  previous: Optional[np.ndarray], current: np.ndarray) -> Optional[GridPatch]:
    """The bounding box of cells that changed since `previous`, or None if none did."""
    if previous is not None and previous.shape != current.shape:
        raise ValueError("previous %r and current %r grids differ in shape" % (previous.shape, current.shape))
    changed = np.ones(current.shape, bool) if previous is None else previous != current
    rows, cols = np.nonzero(changed)
    if rows.size == 0:
        return None
    y0, y1, x0, x1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    return GridPatch(drone_id, stamp_s, resolution, (int(x0), int(y0)), current[y0:y1, x0:x1].copy())
