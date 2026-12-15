"""The fused object memory: which detections are the same object, how sure the memory is, what to do next.

PIGEON's ``FusionPointCloudMap`` (``pigeon/mapping/fusion_pointcloud_map.py``,
``update_map`` and ``_refresh_object_lists``), one frame at a time:

1. **Fuse the detections.** Each mask becomes a cleaned cloud
   (``extraction.detection_track``). A detection is fused only if its
   confidence is above the suspect threshold and its nearest point is more
   than a metre away in plan view. It joins the object it shares the most
   voxels with -- more than 20 -- and otherwise starts a new one. Whether
   fused or not, a detection that overlaps an object puts that object in
   sight.
2. **Count what was not detected.** An object no detection overlapped, whose
   voxels the frame's scene cloud does overlap, was in view and went
   undetected: its confidence is averaged with a zero weighted by the
   overlap.
3. **Ask the verifier.** At most once per frame, when no confirmed object is
   in sight, the frame is shown to the verifier for a suspected object in
   sight that has had fewer than five answers and none in the last three
   steps; the answer is applied to every suspected object in sight.
4. **Look from elsewhere.** An object the agent has just stood beside, at the
   viewpoint it was sent to, has its frames shown to the verifier together
   (``viewpoints.mark_view_visited``).
5. **Sort.** A *suspected* object has confidence above the suspect threshold
   and is not blacklisted; a *reliable* one is confirmed -- the verifier's
   last answer about it was yes -- labelled as the target above all its other
   labels, and either above the reliable threshold or answered "true" three
   times (a detector score of 0.30 confirmed three times reaches only 0.52,
   so this second way is how a weakly detected object becomes a goal).
   Reliable objects are walked to; suspected ones are looked at again
   (``view_offers``). With nowhere left to explore, the caller may ask for
   the best unreliable object instead (``navigation_goal(fallback=True)``).

Nothing here forgets by itself: no time decay, no pruning, no merging of two
objects. An object leaves the memory only through :meth:`FusedObjectMap.remove_object`.

The verifier is a callback: ``confirm(image_ids, multiview)`` returns one of
``confirmation.RESPONSES`` or None. This module never sees an image.

numpy only; Python 3.8 syntax.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from sparx_agency.core.mapping.objects.pointcloud_fusion.confirmation import apply_response
from sparx_agency.core.mapping.objects.pointcloud_fusion.extraction import FrameCloud, detection_track, scene_keys
from sparx_agency.core.mapping.objects.pointcloud_fusion.navigation_goal import (
    GoalSelector, navigation_points, walkable_objects)
from sparx_agency.core.mapping.objects.pointcloud_fusion.settings import FusionSettings
from sparx_agency.core.mapping.objects.pointcloud_fusion.tracks import (
    FusedObject, LabelTrack, best_label, merge_track, track_center)
from sparx_agency.core.mapping.objects.pointcloud_fusion.view_offers import give_up_views_near, offered_views
from sparx_agency.core.mapping.objects.pointcloud_fusion.viewpoints import (
    FloorGrid, assign_view_positions, mark_view_visited, view_positions)
from sparx_agency.core.mapping.objects.pointcloud_fusion.voxels import EMPTY, shared_voxels, voxel_points

Confirm = Callable[[Sequence[int], bool], Optional[str]]


class FusedObjectMap:
    """Object hypotheses for one target label over one episode."""

    def __init__(self, target: str, settings: Optional[FusionSettings] = None,
                 rng: Optional[np.random.Generator] = None) -> None:
        self.target = str(target)
        self.settings = settings or FusionSettings()
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.objects: List[FusedObject] = []
        self.suspected: List[FusedObject] = []
        self.reliable: List[FusedObject] = []
        self.goal = GoalSelector(self.settings)
        self.step = 0
        self.scene = EMPTY
        self.image_id: Optional[int] = None
        self.floor: Optional[FloorGrid] = None
        self.records: List[Dict[str, Any]] = []         # this frame's detections, one row each
        self.confirmations: List[Dict[str, Any]] = []   # this frame's applied verifier answers
        self._created = 0

    # -- one frame ---------------------------------------------------------------------------------------------
    def observe_empty(self, image_id: int, pixels: int) -> None:
        """An answered empty frame before any track exists; no scene voxels can be used."""
        if self.objects:
            raise ValueError("a live object needs the observed scene for negative evidence")
        count = self.settings.scene_cloud_points
        if pixels > count:
            self.rng.choice(pixels, count, replace=False)  # same draw as scene_keys, no change to later samples
        self.step += 1
        self.image_id, self.floor, self.scene = image_id, None, EMPTY
        self.records, self.confirmations = [], []

    def update(self, frame: FrameCloud, detections: Sequence[Tuple[np.ndarray, float]], *, image_id: int,
               yaw: float, floor: Optional[FloorGrid] = None, floor_id: Any = None,
               confirm: Optional[Confirm] = None) -> None:
        """Fuse one frame.

        Args:
            frame: The frame's world points.
            detections: ``(mask, confidence)`` of each box of the target label.
            image_id: The caller's name for this frame, handed back to ``confirm``.
            yaw: The agent's heading, radians, for the viewpoint test.
            floor: The floor viewpoints are placed on; None places none.
            floor_id: The storey the agent stands on, stamped on new objects.
            confirm: The verifier; None asks nothing.
        """
        self.step += 1
        self.image_id, self.floor = image_id, floor
        self.records, self.confirmations = [], []
        self.scene = scene_keys(frame, self.settings, self.rng)
        for mask, confidence in detections:
            track, record = detection_track(frame, mask, confidence, self.settings, self.rng)
            self.records.append(record)
            if track is not None:
                self._fuse(track, frame.position, floor_id, record)
        self._refresh(frame.position, float(yaw), confirm)

    def _fuse(self, track: LabelTrack, position: np.ndarray, floor_id: Any, record: Dict[str, Any]) -> None:
        s = self.settings
        overlaps = [shared_voxels(obj.keys(), track.keys) for obj in self.objects]
        for obj, overlap in zip(self.objects, overlaps):
            if overlap > s.min_intersection_voxels:
                obj.in_sight = True
        match = None
        if overlaps and max(overlaps) > s.min_intersection_voxels:
            match = self.objects[int(np.argmax(overlaps))]
        points = voxel_points(track.keys, s.voxel_size_m)
        nearest = points[int(np.argmin(np.linalg.norm(points - position, axis=1)))]
        range_m = float(np.linalg.norm(nearest[:2] - position[:2]))
        record.update(closest_distance_m=range_m, matched_object_id=None if match is None else int(match.id))
        if track.confidence <= s.suspected_threshold:
            record["status"] = "below_suspected_threshold"
            return
        if range_m <= s.min_detection_range_m:
            record["status"] = "too_close_to_agent"
            return
        if match is None:
            self._created += 1
            match = FusedObject(labels={self.target: track}, id=self._created, best_label=self.target,
                                floor_id=floor_id, center=track_center(track, s.voxel_size_m))
            self.objects.append(match)
            self._draw_views(match)
            record.update(status="created", created_object_id=int(match.id))
            return
        destination = match.track(self.target)
        merge_track(track, destination)
        match.in_sight = True
        match.center = track_center(destination, s.voxel_size_m)
        if match.need_more_view_pos:
            self._draw_views(match)
        record.update(status="merged", confidence_after=float(destination.confidence))

    def _draw_views(self, obj: FusedObject) -> None:
        if self.floor is None or obj.center is None:
            obj.need_more_view_pos = True
            return
        s = self.settings
        rays = s.dense_view_rays if obj.dense_view_sampling_attempted else s.view_rays
        positions = view_positions(obj.center, voxel_points(obj.keys(), s.voxel_size_m), self.floor, s, rays)
        if positions is not None:
            assign_view_positions(obj, positions, self.image_id, s)

    def _refresh(self, position: np.ndarray, yaw: float, confirm: Optional[Confirm]) -> None:
        s = self.settings
        confirmed_in_sight = any(obj.in_sight and obj.confirmed for obj in self.objects)
        asked, response = False, None
        self.suspected = []
        for obj in self.objects:
            if not obj.in_sight and shared_voxels(obj.keys(), self.scene) > s.min_intersection_voxels:
                obj.in_sight = True
                for track in obj.tracks():           # in view and not detected: a zero, weighted by the overlap
                    merge_track(LabelTrack(volume=shared_voxels(track.keys, self.scene)), track)
            if obj.in_sight:
                if (confirm is not None and not asked and not confirmed_in_sight and self.is_suspected(obj)
                        and obj.confirmation_count < s.max_confirmations
                        and self.step - obj.last_confirm_step >= s.confirm_gap_steps):
                    asked, response = True, confirm([self.image_id], False)
                if response is not None and self.is_suspected(obj):
                    self._apply(obj, response, "single_view")
                obj.best_label = best_label(obj)
            obj.in_sight = False
            # Listed before its viewpoint is checked, as upstream: an answer given there shows on the next frame.
            if self.is_suspected(obj) and not self.is_reliable(obj):
                self.suspected.append(obj)
            if mark_view_visited(obj, position[:2], yaw, self.floor, self.image_id, s):
                images = list(dict.fromkeys(i for i in (obj.image_ids or ()) if i is not None))
                if confirm is not None and images and obj.confirmation_count < s.max_confirmations:
                    obj.directional_confirmation_count += 1
                    self._apply(obj, confirm(images, True), "multiview")
        self.reliable = [obj for obj in self.objects if self.is_reliable(obj)]

    def _apply(self, obj: FusedObject, response: Optional[str], context: str) -> None:
        record = apply_response(obj, self.target, response, self.step, self.settings, context)
        if record is not None:
            self.confirmations.append(record)

    # -- what the memory believes ------------------------------------------------------------------------------
    def is_suspected(self, obj: FusedObject) -> bool:
        track = obj.labels.get(self.target)
        return track is not None and not obj.blacklisted and track.confidence > self.settings.suspected_threshold

    def is_reliable(self, obj: FusedObject) -> bool:
        s, track = self.settings, obj.labels.get(self.target)
        if track is None or track.is_empty or obj.best_label != self.target or not obj.confirmed:
            return False
        return (track.confidence > s.reliable_threshold
                or (s.dense_view_sampling and obj.true_confirmation_count >= s.reliable_true_confirmations))

    def has_object(self, floor_id: Any = None) -> bool:
        """Whether a reliable object is known (on storey ``floor_id`` when given)."""
        return any(self._on_floor(obj, floor_id) for obj in self.reliable)

    def navigation_goal(self, agent_xy, floor_id: Any = None, fallback: bool = False) -> Optional[np.ndarray]:
        """The point to walk to from ``agent_xy``, ``(2,)``, or None.

        The nearest point, in plan view, of the reliable objects. With
        ``fallback`` and no reliable object at all, of the best unreliable
        candidates instead (``navigation_goal.walkable_objects``) -- for a
        caller that has nowhere left to explore.
        """
        objects = [obj for obj in walkable_objects(self.objects, self.reliable, self.target, self.settings, fallback)
                   if self._on_floor(obj, floor_id)]
        scene = voxel_points(self.scene, self.settings.voxel_size_m) if len(self.scene) else None
        points, ids = navigation_points(objects, self.target, scene, self.settings)
        return self.goal.select(points, ids, agent_xy)

    def suspected_views(self, floor_id: Any = None) -> List[Tuple[FusedObject, np.ndarray]]:
        """``(object, viewpoint)`` for every suspected object still owed a look (``view_offers.offered_views``)."""
        return offered_views(self, floor_id)

    def mark_view_inaccessible(self, xy) -> None:
        """Give up the viewpoint in force of every suspected object that lies within reach of ``xy``."""
        give_up_views_near(self, xy)

    def remove_object(self, object_id: int) -> bool:
        """Forget one object without blacklisting anything; True when it existed."""
        before = len(self.objects)
        self.objects = [obj for obj in self.objects if obj.id != int(object_id)]
        self.suspected = [obj for obj in self.suspected if obj.id != int(object_id)]
        self.reliable = [obj for obj in self.reliable if obj.id != int(object_id)]
        self.goal.forget(object_id)
        return len(self.objects) < before

    def object(self, object_id: Optional[int]) -> Optional[FusedObject]:
        """The object numbered ``object_id``, or None."""
        return next((obj for obj in self.objects if object_id is not None and obj.id == int(object_id)), None)

    def referenced_images(self) -> set:
        """The frame ids any object may still show the verifier."""
        return {i for obj in self.objects for i in (obj.image_ids or ()) if i is not None}

    @staticmethod
    def _on_floor(obj: FusedObject, floor_id: Any) -> bool:
        return floor_id is None or obj.floor_id is None or obj.floor_id == floor_id

    def diagnostics(self) -> Dict[str, Any]:
        rows = []
        for obj in self.objects:
            track = obj.labels.get(self.target)
            rows.append({"id": int(obj.id), "confidence": None if track is None else round(float(track.confidence), 4),
                         "volume": None if track is None else int(track.volume), "confirmed": bool(obj.confirmed),
                         "blacklisted": bool(obj.blacklisted), "confirmations": int(obj.confirmation_count),
                         "true_confirmations": int(obj.true_confirmation_count),
                         "active_confirmations": int(obj.directional_confirmation_count),
                         "views_open": int(np.count_nonzero(obj.view_pos_valid)),
                         "views_visited": int(obj.visited_view_pos_count),
                         "dense_views": bool(obj.dense_view_sampling_attempted), "floor_id": obj.floor_id,
                         "center": None if obj.center is None else [round(float(v), 3) for v in obj.center]})
        return {"step": int(self.step), "objects": rows, "suspected": [int(o.id) for o in self.suspected],
                "reliable": [int(o.id) for o in self.reliable], "detections": list(self.records),
                "confirmations": list(self.confirmations)}
