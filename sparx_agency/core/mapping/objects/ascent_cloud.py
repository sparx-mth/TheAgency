"""One floor's target cloud (ASCENT object_point_cloud_map.py, 8f7bbf90).

World coordinates are metres. Separate arrays per sighting replace upstream's
random floating-point IDs; pruning still removes the whole provisional group.
The sparse XY cell sets are equivalent to the two binary top-down maps, with
no array-origin offset or finite-map boundary.
"""
from __future__ import annotations

import numpy as np


class AscentCloud:
    pixels_per_m = 20
    first_sighting_m = 1.0
    update_min_m = 0.5

    def __init__(self):
        self.trusted = []
        self.provisional = {}
        self.marked = set()
        self.disabled = set()
        self.previous_goal = None
        self._next_id = 0

    def add(self, points, provisional, camera_xyz):
        """Append one clustered mask. Never remap a disabled cell, even from a new view."""
        if not len(points):
            return False
        keys = np.rint(points[:, :2] * self.pixels_per_m).astype(np.int64)
        cells, inverse = np.unique(keys, axis=0, return_inverse=True)
        cells = [tuple(row) for row in cells]
        allowed = np.array([cell not in self.disabled for cell in cells])
        if not allowed.any():
            return False
        keep = allowed[inverse.reshape(-1)]
        points, provisional = points[keep], provisional[keep]
        cells = {cell for cell, ok in zip(cells, allowed) if ok}
        nearest = np.linalg.norm(points - camera_xyz, axis=1).min()
        # Step 3.5 requests VLFM's 1 m gate for a first sighting; ASCENT
        # itself rejects updates at <= 0.5 m, including repeat sightings.
        if nearest < self.first_sighting_m and self.marked.isdisjoint(cells):
            return False
        self.marked.update(cells)
        if nearest <= self.update_min_m:
            return False
        if not provisional.all():
            self.trusted.append(points[~provisional])
        if provisional.any():
            self._next_id += 1
            self.provisional[self._next_id] = points[provisional]
        return True

    def prune(self, previous_ids, camera_xyz, yaw, hfov, max_depth):
        """Remove older provisional groups now seen within the half-range cone.

        A re-detection supplies a new group or trusted points. Only call this
        on answered frames: service failure is not negative evidence.
        """
        for key in previous_ids:
            delta = self.provisional[key] - camera_xyz
            theta = np.arctan2(delta[:, 1], delta[:, 0]) - yaw
            bearing = (theta + np.pi) % (2 * np.pi) - np.pi
            if np.any((np.linalg.norm(delta, axis=1) <= max_depth * 0.5) & (np.abs(bearing) <= hfov / 2)):
                del self.provisional[key]

    def select(self, camera_xyz):
        """Return the hysteretic planar goal and *independent* raw terminal distance.

        ASCENT steers to the closest point in XY. Its STOP measure is the XY
        range of the point closest in XYZ (map_controller.py:845-866).
        """
        groups = self.trusted or list(self.provisional.values())
        if not groups:
            self.previous_goal = None
            return None
        points = np.concatenate(groups)
        delta = points - camera_xyz
        dxy = np.einsum('ij,ij->i', delta[:, :2], delta[:, :2])
        nearest = int(np.argmin(dxy))
        goal = points[nearest, :2]
        if self.previous_goal is not None:
            shift = np.linalg.norm(goal - self.previous_goal)
            if shift < 0.1 or (shift < 0.5 and dxy[nearest] > 4.0):
                goal = self.previous_goal
        self.previous_goal = goal.copy()
        terminal = int(np.argmin(dxy + delta[:, 2] ** 2))
        return tuple(map(float, goal)), float(np.sqrt(dxy[terminal]))

    def suppress(self):
        """Disable *all* currently marked cells, clear the map and all clouds (not a radius ban)."""
        self.disabled.update(self.marked)
        self.marked.clear()
        self.trusted.clear()
        self.provisional.clear()
        self.previous_goal = None
