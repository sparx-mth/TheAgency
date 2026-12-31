"""Everything one drone knows about the fleet, fed by a single `ingest`."""
from __future__ import annotations

import math
from typing import Dict, Set

import numpy as np
from skimage.draw import line

from sparx_agency.core.planning.environment import OccupancyGrid2D

from sparx_agency.core.planning.exploration.fleet.claims import ClaimBoard
from sparx_agency.core.planning.exploration.fleet.detections import DetectionBoard
from sparx_agency.core.planning.exploration.fleet.grid_merge import SharedGrid
from sparx_agency.core.planning.exploration.fleet.messages import (
    FREE, OCCUPIED, Capabilities, Detection, FailedViewpoint, GridPatch, Intent, PoseReport, RegionDone, Status)

# Inside a drone's own body: SJTU half width 0.26 m less half a 0.1 m cell, since cells are tested
# by centre. At 0.3 m it freed the face of walls passed at standoff and opened their insides as frontier.
TRAIL_RADIUS_M = 0.2
# A camera sees other drones, never its own: a layer is freed of the other drones' trails only. A drone's own
# trail freed the walls it grazed (Roosters pass 0.1 m from walls) and left their insides as endless frontier.
# Longer jumps between our own 10 Hz poses are resets or gaps, not flight.
MAX_FLOWN_STEP_M = 1.0


class FleetState:

    def __init__(self, own_id: str, grid: SharedGrid, claims: ClaimBoard, detections: DetectionBoard):
        if claims.own_id != own_id:
            raise ValueError("ClaimBoard belongs to %r, not %r" % (claims.own_id, own_id))
        self.own_id = own_id
        self.grid = grid
        self.claims = claims
        self.detections = detections
        self.capabilities: Dict[str, Capabilities] = {}
        self.poses: Dict[str, PoseReport] = {}
        self.statuses: Dict[str, Status] = {}
        self.regions_done: Dict[str, Set[str]] = {}
        self.trails: Dict[str, np.ndarray] = {}   # per drone: cells its body has swept
        self.flown = np.zeros(grid.shape, bool)   # cells our own centre has passed through
        self._last_flown = None

    def mark_trail(self, drone_id: str, x: float, y: float) -> None:
        trail = self.trails.setdefault(drone_id, np.zeros(self.grid.shape, bool))
        p = self.grid.params
        cx, cy = (x - p.origin_x) / p.resolution, (y - p.origin_y) / p.resolution
        r = TRAIL_RADIUS_M / p.resolution
        x0, x1 = max(0, int(math.floor(cx - r))), min(trail.shape[1], int(math.ceil(cx + r)) + 1)
        y0, y1 = max(0, int(math.floor(cy - r))), min(trail.shape[0], int(math.ceil(cy + r)) + 1)
        if x0 >= x1 or y0 >= y1:
            return
        yy, xx = np.ogrid[y0:y1, x0:x1]
        trail[y0:y1, x0:x1] |= (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= r ** 2

    def mark_flown(self, x: float, y: float) -> None:
        """Our centre's path as a connected line of cells: a corridor this body has proven it fits."""
        p = self.grid.params
        cell = (int((y - p.origin_y) / p.resolution), int((x - p.origin_x) / p.resolution))
        rows, cols = self.flown.shape
        if not (0 <= cell[0] < rows and 0 <= cell[1] < cols):
            self._last_flown = None
            return
        last = self._last_flown
        if last is not None and math.hypot(cell[0] - last[0], cell[1] - last[1]) * p.resolution <= MAX_FLOWN_STEP_M:
            self.flown[line(last[0], last[1], cell[0], cell[1])] = True
        self.flown[cell] = True
        self._last_flown = cell

    def others_trails(self, drone_id: str) -> np.ndarray:
        """Where drone_id's camera may have mapped another drone's body."""
        swept = np.zeros(self.grid.shape, bool)
        for other, trail in self.trails.items():
            if other != drone_id:
                swept |= trail
        return swept

    def erase_others_trails(self, grid: np.ndarray, drone_id: str) -> None:
        """In place, on drone_id's layer: occupied cells where other drones flew are drones, not walls."""
        grid[self.others_trails(drone_id) & (grid == OCCUPIED)] = FREE

    def planning_grid(self) -> OccupancyGrid2D:
        return self.grid.merged(freed=self.others_trails)

    def ingest(self, message) -> None:
        if isinstance(message, GridPatch):
            self.grid.apply(message)
        elif isinstance(message, Intent):
            self.claims.record_intent(message)
        elif isinstance(message, FailedViewpoint):
            self.claims.record_failure(message)
        elif isinstance(message, Detection):
            self.detections.add(message)
        elif isinstance(message, PoseReport):
            self._keep_latest(self.poses, message)
            self.mark_trail(message.drone_id, message.x, message.y)
        elif isinstance(message, Status):
            self._keep_latest(self.statuses, message)
        elif isinstance(message, Capabilities):
            self.capabilities[message.drone_id] = message
        elif isinstance(message, RegionDone):
            self.regions_done.setdefault(message.region_id, set()).add(message.drone_id)
        else:
            raise TypeError("Unknown fleet message %r" % type(message).__name__)

    def region_done(self, region_id: str) -> bool:
        return bool(self.regions_done.get(region_id))

    def peers(self) -> Set[str]:
        known = set(self.capabilities) | set(self.poses) | set(self.statuses)
        return known - {self.own_id}

    @staticmethod
    def _keep_latest(table, message) -> None:
        latest = table.get(message.drone_id)
        if latest is None or message.stamp_s >= latest.stamp_s:
            table[message.drone_id] = message
