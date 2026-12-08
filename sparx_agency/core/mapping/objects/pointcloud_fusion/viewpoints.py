"""Where to stand to look at a suspected object again, and whether the agent has stood there.

PIGEON does not trust a detection it has seen from one side. Around every
fused object it draws candidate viewpoints (``_generate_view_positions``):
eight rays from the object's centre, each marched outward in 10 cm samples
from just beyond the object's own radius to a viewing distance of twice its
diameter (between 1 and 3 m). A ray ends where the floor is no longer
explored, or where something tall enough to hide the object stands beyond
the object's own radius; the last sample of it the agent could stand on is
that ray's viewpoint. When the agent later stands within 0.6 m of the
viewpoint it was sent to, facing the object's centre to within 15 degrees,
the viewpoint is visited (``_mark_view_visited``) and the frame taken there
joins the frames shown to the verifier; after three visits the object's
remaining viewpoints are given up.

An object whose viewpoints all ran out before three were visited is given a
second, dense set once (32 rays; ``FusedObjectMap.suspected_views`` decides
when): a dense viewpoint within 0.3 m of one already given up is given up
with it, so the second set only adds places the first did not try.

The floor is whatever the caller's map says it is (:class:`FloorGrid`): this
module reads boolean grids and never a simulator.

numpy only; Python 3.8 syntax.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import numpy as np

from sparx_agency.core.mapping.objects.pointcloud_fusion.settings import FusionSettings
from sparx_agency.core.mapping.objects.pointcloud_fusion.tracks import FusedObject


@dataclass(frozen=True)
class FloorGrid:
    """The floor as the caller's map knows it.

    Attributes:
        explored: ``(H, W)`` bool, indexed ``[gy, gx]`` -- floor the agent
            has observed and its body fits on. A viewing ray ends at the
            first sample that is not.
        steppable: ``(H, W)`` bool -- explored floor the agent can walk to.
            A viewpoint is always one of these.
        origin_x: World x of the grid's corner, metres.
        origin_y: World y of the grid's corner.
        resolution: Cell edge, metres.
        sight_blocked: ``(H, W)`` bool, or None for "nowhere" -- cells where
            something stands tall enough to hide the object from a camera
            behind it (upstream: within the body's dilation of points in the
            decimetre under the camera). A viewing ray ends at the first
            such sample beyond the object's own radius.
    """

    explored: np.ndarray
    steppable: np.ndarray
    origin_x: float
    origin_y: float
    resolution: float
    sight_blocked: Optional[np.ndarray] = None

    def _cells(self, xy) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        gx = np.floor((xy[:, 0] - self.origin_x) / self.resolution).astype(np.int64)
        gy = np.floor((xy[:, 1] - self.origin_y) / self.resolution).astype(np.int64)
        height, width = self.explored.shape
        return gx, gy, (gx >= 0) & (gx < width) & (gy >= 0) & (gy < height)

    def lookup(self, xy) -> Tuple[np.ndarray, np.ndarray]:
        """``(explored, steppable)`` at each ``(x, y)``; both False off the grid."""
        gx, gy, inside = self._cells(xy)
        explored = np.zeros(len(gx), dtype=bool)
        steppable = np.zeros(len(gx), dtype=bool)
        explored[inside] = self.explored[gy[inside], gx[inside]]
        steppable[inside] = self.steppable[gy[inside], gx[inside]]
        return explored, steppable

    def sight_blocked_at(self, xy) -> np.ndarray:
        """Whether the view is blocked at each ``(x, y)``; False off the grid and without a mask."""
        gx, gy, inside = self._cells(xy)
        blocked = np.zeros(len(gx), dtype=bool)
        if self.sight_blocked is not None:
            blocked[inside] = self.sight_blocked[gy[inside], gx[inside]]
        return blocked


def view_positions(center, points: np.ndarray, floor: FloorGrid, settings: FusionSettings,
                   rays: Optional[int] = None) -> Optional[np.ndarray]:
    """The viewpoints around an object, one per ray that has one.

    Args:
        center: The object's centre, ``(3,)`` or ``(2,)``.
        points: ``(N, 3)`` the object's cloud; its bounding box sizes the viewing distance.
        floor: The floor to stand on.
        settings: The memory's constants.
        rays: Directions to try; ``settings.view_rays`` when None (the dense
            redraw passes ``settings.dense_view_rays``).

    Returns:
        ``(K, 2)`` world points, ``K`` up to ``rays``; or None when the
        object is so large that the rays would start beyond the viewing
        distance (the object's viewpoints are then left as they were).
    """
    s = settings
    count = int(s.view_rays if rays is None else rays)
    diameter = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    radius = diameter / 2.0
    reach = max(s.view_min_radius_m, min(diameter * s.view_diameter_gain, s.view_max_radius_m))
    last = int(reach / s.view_step_m)
    first = max(1, int(math.ceil(min(max(s.view_start_min_m, radius + s.view_start_margin_m), reach)
                                 / s.view_step_m)))
    if first > last:
        return None
    distances = np.arange(first, last + 1, dtype=np.float64) * s.view_step_m
    origin = np.asarray(center, dtype=np.float64)[:2]
    found = []
    for angle in np.arange(count) * (2.0 * math.pi / count):
        samples = origin + distances[:, None] * np.array([math.cos(angle), math.sin(angle)])
        explored, steppable = floor.lookup(samples)
        # Unknown floor ends a ray; so does a sight-blocking obstacle once the ray has left the object itself.
        stops = np.flatnonzero(~explored | (floor.sight_blocked_at(samples) & (distances > radius)))
        end = int(stops[0]) if len(stops) else len(samples)
        standing = np.flatnonzero(steppable[:end])
        if len(standing):
            found.append(samples[standing[-1]])
    return np.asarray(found, dtype=np.float64).reshape(-1, 2)


def assign_view_positions(obj: FusedObject, positions: np.ndarray, image_id: Optional[int],
                          settings: FusionSettings) -> None:
    """Replace ``obj``'s viewpoints, carrying over what was known of the old ones.

    A new viewpoint within ``view_match_m`` of an old one inherits whether it
    may still be visited; on the dense redraw one within
    ``dense_invalid_radius_m`` of an old viewpoint already given up is given
    up too; the viewpoint the agent was walking to stays the one in force
    when a new one lies within ``view_resubmit_m`` of it. Every viewpoint's
    verifier frame starts as ``image_id`` -- the frame the object was seen in
    when they were drawn.
    """
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
    valid = np.ones(len(positions), dtype=bool)
    previous, previous_valid, walking_to = obj.view_positions, obj.view_pos_valid, obj.last_submitted_view_pos
    obj.last_submitted_view_pos = None
    if len(previous) and len(positions):
        apart = np.linalg.norm(previous[:, None, :] - positions[None, :, :], axis=-1)
        old, new = np.where(apart <= settings.view_match_m)
        valid[new] = previous_valid[old]
        if obj.dense_view_sampling_attempted and not previous_valid.all():
            valid[(apart[~previous_valid] < settings.dense_invalid_radius_m).any(axis=0)] = False
        if walking_to is not None and walking_to < len(previous):
            nearest = int(np.argmin(apart[walking_to]))
            if apart[walking_to, nearest] < settings.view_resubmit_m:
                obj.last_submitted_view_pos = nearest
    obj.view_positions, obj.view_pos_valid = positions, valid
    obj.need_more_view_pos = len(positions) < settings.min_view_positions
    if image_id is not None:
        obj.image_ids = [image_id] * len(positions)


def mark_view_visited(obj: FusedObject, agent_xy, yaw: float, floor: Optional[FloorGrid],
                      image_id: Optional[int], settings: FusionSettings) -> bool:
    """Whether the agent now stands at the viewpoint it was sent to, facing the object; records the visit if so.

    Viewpoints the floor no longer shows as steppable are invalidated first.

    Returns:
        True on the frame a viewpoint is visited: the caller then shows the
        object's frames to the verifier.
    """
    index = obj.last_submitted_view_pos
    if index is None or not len(obj.view_positions):
        return False
    if floor is not None:
        obj.view_pos_valid &= floor.lookup(obj.view_positions)[1]
    if not obj.view_pos_valid[index] or obj.center is None:
        return False
    agent = np.asarray(agent_xy, dtype=np.float64)[:2]
    distance = float(np.linalg.norm(obj.view_positions[index] - agent))
    bearing = math.atan2(float(obj.center[1]) - agent[1], float(obj.center[0]) - agent[0])
    turn = math.remainder(bearing - float(yaw), 2.0 * math.pi)
    if distance > settings.view_arrival_m or abs(turn) > settings.view_alignment_rad:
        return False
    obj.visited_view_pos_count += 1
    if obj.visited_view_pos_count == settings.max_view_visits:
        obj.view_pos_valid[:] = False
    obj.view_pos_valid[index] = False
    if obj.image_ids is not None and index < len(obj.image_ids):
        obj.image_ids[index] = image_id
    return True
