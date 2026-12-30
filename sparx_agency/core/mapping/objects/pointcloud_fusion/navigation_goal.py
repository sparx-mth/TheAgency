"""The point of a confirmed object the agent walks to.

PIGEON navigates to "the closest point on the object point cloud"
(``get_best_object``) and stops when it is near enough. Two refinements of
the released code are kept:

* **The floor under the object is not the object** (``_get_navigation_label_pcd``).
  A mask often includes a strip of floor at the object's foot, and with a
  stop distance under a metre a goal on that strip stops the agent short.
  The floor beside the object is estimated from the frame's scene cloud --
  the 10th percentile of the heights within 1 m in plan view -- and the
  object's points no more than 8 cm above it are left out, unless the object
  hangs clear of the floor, reaches below it, or the filter would leave too
  little. The fused cloud itself is never changed.
* **The goal does not jitter** (``get_best_object``). The nearest point
  changes with every step; the goal is replaced only when it moved 10 cm or
  more, and then only if it moved half a metre or the agent is within 2 m.

numpy only; Python 3.8 syntax.
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from sparx_agency.core.mapping.objects.pointcloud_fusion.settings import FusionSettings
from sparx_agency.core.mapping.objects.pointcloud_fusion.tracks import FusedObject
from sparx_agency.core.mapping.objects.pointcloud_fusion.voxels import voxel_points


def walkable_objects(objects: Sequence[FusedObject], reliable: Sequence[FusedObject], label: str,
                     settings: FusionSettings, fallback: bool = False) -> List[FusedObject]:
    """The objects whose points are goal candidates (upstream's ``_filter_objects``).

    Normally the reliable ones. With ``fallback`` -- the caller has nowhere
    left to explore -- and no reliable object, every object at or above
    ``fallback_confidence`` is a candidate, and failing any, the single most
    confident one when it is above ``fallback_best_confidence``. A
    blacklisted object, or one without a cloud for ``label``, never is.

    Args:
        objects: Every object of the memory, in creation order.
        reliable: The reliable ones among them.
        label: The target label.
        settings: The memory's constants.
        fallback: Whether an unreliable object may be walked to.
    """
    relaxed = bool(fallback) and not len(reliable)
    chosen, best, best_confidence = [], None, 0.0
    for obj in (objects if relaxed else reliable):
        track = obj.labels.get(label)
        if track is None or track.is_empty or obj.blacklisted:
            continue
        if not relaxed or track.confidence >= settings.fallback_confidence:
            chosen.append(obj)
        elif track.confidence > best_confidence:
            best, best_confidence = obj, track.confidence
    if not chosen and best is not None and best_confidence > settings.fallback_best_confidence:
        chosen.append(best)
    return chosen


def navigation_points(objects: Iterable[FusedObject], label: str, scene_points: Optional[np.ndarray],
                      settings: FusionSettings) -> Tuple[np.ndarray, np.ndarray]:
    """The points of ``objects`` worth walking to, with the object each belongs to.

    Args:
        objects: The confirmed objects.
        label: The target label whose cloud is read.
        scene_points: ``(M, 3)`` the latest frame's scene cloud, for the
            floor estimate; None or empty when there is none.
        settings: The memory's constants.

    Returns:
        ``(points, ids)``: ``(N, 3)`` world points and ``(N,)`` object ids.
    """
    s = settings
    clouds, ids = [], []
    for obj in objects:
        track = obj.labels.get(label)
        if track is None or track.is_empty:
            continue
        cloud = voxel_points(track.keys, s.voxel_size_m)
        lowest = float(cloud[:, 2].min())
        floor = None
        if scene_points is not None and len(scene_points):
            offset = scene_points[:, :2] - cloud[:, :2].mean(axis=0)
            local = scene_points[(offset * offset).sum(axis=1) <= s.floor_radius_m ** 2]
            if len(local) >= s.floor_min_points:
                floor = float(np.percentile(local[:, 2], s.floor_percentile))
        if floor is None:
            floor = lowest                     # the floor is not in view: the mask's lower edge stands in for it
        gap = lowest - floor
        if -s.floor_gap_below_m <= gap <= s.floor_gap_above_m:
            keep = cloud[:, 2] > floor + s.floor_clearance_m
            needed = max(s.floor_min_retained,
                         min(s.floor_max_retained, int(math.ceil(s.floor_retained_fraction * len(cloud)))))
            if int(keep.sum()) >= needed:
                cloud = cloud[keep]
        clouds.append(cloud)
        ids.append(np.full(len(cloud), int(obj.id), dtype=np.int64))
    if not clouds:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.int64)
    return np.concatenate(clouds, axis=0), np.concatenate(ids, axis=0)


class GoalSelector:
    """The goal point in force, with the hysteresis that keeps it from following every step."""

    def __init__(self, settings: FusionSettings) -> None:
        self.settings = settings
        self.xy: Optional[np.ndarray] = None
        self.object_id: Optional[int] = None

    def reset(self) -> None:
        self.xy = self.object_id = None

    def forget(self, object_id: int) -> None:
        """Drop the goal when it belongs to an object that no longer exists."""
        if self.object_id == int(object_id):
            self.reset()

    def select(self, points: np.ndarray, ids: np.ndarray, agent_xy) -> Optional[np.ndarray]:
        """The goal for an agent at ``agent_xy``: the nearest point in plan view, unless the old goal still holds.

        Returns:
            ``(2,)`` world point, or None when there are no points (the goal
            point itself is remembered, as upstream; the object is not).
        """
        if not len(points):
            self.object_id = None
            return None
        s = self.settings
        agent = np.asarray(agent_xy, dtype=np.float64)[:2]
        nearest = int(np.argmin(np.linalg.norm(points[:, :2] - agent, axis=1)))
        candidate = points[nearest, :2]
        if self.xy is not None:
            moved = float(np.linalg.norm(candidate - self.xy))
            away = float(np.linalg.norm(agent - candidate))
            if moved < s.goal_keep_m or (moved < s.goal_keep_far_m and away > s.goal_far_range_m):
                return self.xy
        self.xy, self.object_id = candidate.copy(), int(ids[nearest])
        return self.xy
