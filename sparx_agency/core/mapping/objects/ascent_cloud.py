"""One candidate's target cloud (ASCENT object_point_cloud_map.py, 8f7bbf90).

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
        self.previous_goal = self._goal_group = self.goal_source = None
        self.terminal_xyz = self.terminal_source = None
        self.last_admission = None
        self._sources = {}
        self._next_id = 0

    def add(self, points, provisional, camera_xyz, *, source=None):
        """Append one clustered mask. Never remap a disabled cell, even from a new view."""
        if not len(points):
            self.last_admission = "empty"
            return False
        keys = np.rint(points[:, :2] * self.pixels_per_m).astype(np.int64)
        cells, inverse = np.unique(keys, axis=0, return_inverse=True)
        cells = [tuple(row) for row in cells]
        allowed = np.array([cell not in self.disabled for cell in cells])
        if not allowed.any():
            self.last_admission = "disabled_cells"
            return False
        keep = allowed[inverse.reshape(-1)]
        points, provisional = points[keep], provisional[keep]
        cells = {cell for cell, ok in zip(cells, allowed) if ok}
        nearest = np.linalg.norm(points - camera_xyz, axis=1).min()
        # Step 3.5 requests VLFM's 1 m gate for a first sighting; ASCENT
        # itself rejects updates at <= 0.5 m, including repeat sightings.
        if nearest < self.first_sighting_m and self.marked.isdisjoint(cells):
            self.last_admission = "first_sighting_range"
            return False
        self.marked.update(cells)
        if nearest <= self.update_min_m:
            self.last_admission = "refinement_range"
            return False
        if not provisional.all():
            self.trusted.append(points[~provisional])
            self._sources[id(self.trusted[-1])] = source
        if provisional.any():
            self._next_id += 1
            self.provisional[self._next_id] = points[provisional]
            self._sources[id(self.provisional[self._next_id])] = source
        self.last_admission = "admitted"
        return True

    def prune(self, camera_xyz, yaw, hfov, max_depth):
        """Remove provisional groups seen within the half-range cone, including new ones.

        ASCENT calls update_explored *after* adding every mask on this frame.
        A fresh trusted detection survives; a fresh edge-only hit does not
        escape the cone test. Service failures are not negative evidence.
        """
        for key, points in tuple(self.provisional.items()):
            delta = points - camera_xyz
            theta = np.arctan2(delta[:, 1], delta[:, 0]) - yaw
            bearing = (theta + np.pi) % (2 * np.pi) - np.pi
            if np.any((np.linalg.norm(delta, axis=1) <= max_depth * 0.5) & (np.abs(bearing) <= hfov / 2)):
                self._sources.pop(id(points), None)
                del self.provisional[key]

    def forget_before(self, step):
        """Keep the recent approach geometry, not all historical surfaces ever associated."""
        old = {key for key, source in self._sources.items() if source and source['step'] < step}
        if old:
            self.trusted = [pts for pts in self.trusted if id(pts) not in old]
            self.provisional = {k: pts for k, pts in self.provisional.items() if id(pts) not in old}
            for key in old:
                del self._sources[key]
            if id(self._goal_group) in old:
                self.previous_goal = self._goal_group = self.goal_source = None

    def select(self, camera_xyz, *, only_step=None):
        """Return the hysteretic planar goal and *independent* raw terminal distance.

        ASCENT steers to the closest point in XY. Its STOP measure is the XY
        range of the point closest in XYZ (map_controller.py:845-866).
        """
        groups = self.trusted or self.provisional.values()
        if only_step is not None:
            groups = [p for p in groups if (self._sources.get(id(p)) or {}).get('step') == only_step]
        if not groups:
            self.previous_goal = self._goal_group = self.goal_source = None
            self.terminal_xyz = self.terminal_source = None
            return None
        # Each group is bounded by the 5,000-point observation sample. Keep
        # concatenation-order tie breaking without a map-sized scratch array.
        best_xy = best_xyz = np.inf
        for points in groups:
            delta = points - camera_xyz
            dxy = np.einsum('ij,ij->i', delta[:, :2], delta[:, :2])
            i = int(np.argmin(dxy))
            if dxy[i] < best_xy:
                best_xy, goal, owner = dxy[i], points[i, :2], points
            dxyz = dxy + delta[:, 2] ** 2
            j = int(np.argmin(dxyz))
            if dxyz[j] < best_xyz:
                best_xyz, terminal_xy = dxyz[j], dxy[j]
                self.terminal_xyz = tuple(map(float, points[j]))
                self.terminal_source = self._sources.get(id(points))
        if self.previous_goal is not None and any(p is self._goal_group for p in groups):
            shift = np.linalg.norm(goal - self.previous_goal)
            if shift < 0.1 or (shift < 0.5 and best_xy > 4.0):
                goal, owner = self.previous_goal, self._goal_group
        self._goal_group = owner
        self.goal_source = self._sources.get(id(owner))
        self.previous_goal = goal.copy()
        return tuple(map(float, goal)), float(np.sqrt(terminal_xy))

    def suppress(self):
        """Disable *all* currently marked cells, clear the map and all clouds (not a radius ban)."""
        self.disabled.update(self.marked)
        self.marked.clear()
        self.trusted.clear()
        self.provisional.clear()
        self._sources.clear()
        self.terminal_xyz = self.terminal_source = None
        self.previous_goal = self._goal_group = self.goal_source = None
