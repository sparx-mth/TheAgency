"""The check before a STOP: is the region the agent walked to the target, in the frames that saw it?

PIGEON's ``_final_check_before_target_stop``
(``pigeon/planner/vlm_fusion_bev_planner.py`` lines 118-322; on by default,
not in the paper). When the agent arrives within the stop distance of a
reliable object, the object's cloud is checked against the episode's own
frames before STOP is called:

1. **Geometry.** The object's target voxels (at most 12000, evenly thinned)
   are projected into every stored frame whose camera stood 1 to 5 m from
   the object's centre. A frame is kept when at least 12 voxels and 8
   distinct pixels fall inside it.
2. **Re-detection.** The target is detected again on that frame alone
   (OWLv2 at 0.15, whichever detector the class is routed to frame by
   frame; cached per frame) and the box holding the most projected pixels,
   at least 8, is taken.
3. **Depth agreement.** At those pixels with a depth reading (at least 8),
   the reading must match the nearest projected voxel to within the larger
   of 12 cm and 4 % of it. A frame where fewer than 35 % agree shows
   something else standing there, and is dropped.
4. **Views.** Up to four frames: the best by (agreement, detector score)
   first, then each time the one whose bearing differs most from those
   already chosen.
5. **The question.** The frames, each with the convex hull of its agreeing
   pixels outlined in green, are shown to the vision-language model.
   "True" or "Unconfirmed" lets the STOP through. "False" removes the
   object from the memory -- the only way an object is ever deleted.

Anything else -- no frame, the same frames as the last attempt on this
object, an answer that cannot be read -- vetoes this STOP and starts a
cooldown of 10 steps during which an arrival stops unchecked. So in effect
only an explicit "False" prevents a STOP for good, as upstream.

**Kept as released:** the "bearing" of a frame is ``arctan2`` over the
world's x and HEIGHT components of camera minus centre
(``camera_pos[[0, 2]]``, line 219), not x and y. With every camera at one
height it orders frames by their x offset from the object alone. It is
reproduced, not corrected (:data:`BEARING_AXES`).

numpy; OpenCV (imported when a view is outlined) for the hull. Python 3.8 syntax.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from sparx_agency.core.mapping.objects.pointcloud_fusion.voxels import voxel_points
from sparx_agency.core.planning.object_search.closing.pigeon_history import FrameHistory, StoredFrame
from sparx_agency.core.planning.object_search.closing.pigeon_settings import FinalCheckSettings
from sparx_agency.core.planning.object_search.interfaces import RECOVERABLE_DETECTOR_CAUSES
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError

#: The two world components upstream measures a frame's bearing in: x and height (see the module docstring).
BEARING_AXES = (0, 2)
#: The answers that let a STOP through.
PASSING = ("true", "unconfirmed")
Box = Tuple[Tuple[float, float, float, float], float]


@dataclass(frozen=True)
class CheckView:
    """One stored frame in which the object's cloud and the depth image agree."""

    frame: StoredFrame
    pixels: np.ndarray        # (K, 2) int (u, v): the agreeing pixels
    ratio: float              # share of the compared pixels that agree
    compared: int             # pixels compared
    score: float              # the re-detected box's score
    distance: float           # camera to the object's centre, metres
    bearing: float            # radians, in upstream's axes


def projected_pixels(frame: StoredFrame, points: np.ndarray, s: FinalCheckSettings):
    """``(flat, nearest)`` of the cloud in ``frame``, or None when too little of it falls inside.

    ``flat`` holds the distinct pixels (``v * W + u``) the points project to
    and ``nearest`` the depth of the nearest point at every pixel (``inf``
    where none projects).
    """
    pixels, z = frame.project(points)
    height, width = frame.depth_m.shape
    seen = np.isfinite(pixels).all(axis=1) & np.isfinite(z)
    seen &= (z >= float(frame.camera.min_depth_m)) & (z <= float(frame.camera.max_depth_m))
    u = np.rint(pixels[seen, 0]).astype(np.int64)
    v = np.rint(pixels[seen, 1]).astype(np.int64)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if int(np.count_nonzero(inside)) < s.min_points:
        return None
    flat = v[inside] * width + u[inside]
    distinct = np.unique(flat)
    if len(distinct) < s.min_pixels:
        return None
    nearest = np.full(height * width, np.inf)
    np.minimum.at(nearest, flat, z[seen][inside])
    return distinct, nearest


def depth_matched_view(frame: StoredFrame, projection, boxes: Sequence[Box], center: np.ndarray,
                       s: FinalCheckSettings) -> Optional[CheckView]:
    """``frame`` as a :class:`CheckView`, or None when no box holds the cloud or the depth disagrees with it."""
    flat, nearest = projection
    width = frame.depth_m.shape[1]
    u, v = flat % width, flat // width
    best = None
    for (x1, y1, x2, y2), score in boxes:
        inside = (u >= x1) & (u <= x2) & (v >= y1) & (v <= y2)
        count = int(np.count_nonzero(inside))
        if count and (best is None or count > best[0]):
            best = (count, float(score), inside)
    if best is None or best[0] < s.min_pixels:
        return None
    u, v = u[best[2]], v[best[2]]
    depth = frame.depth_m[v, u].astype(np.float64)
    near, far = float(frame.camera.min_depth_m), float(frame.camera.max_depth_m)
    readable = np.isfinite(depth) & (depth > near) & (depth < near + s.max_depth_fraction * (far - near))
    if int(np.count_nonzero(readable)) < s.min_pixels:
        return None
    u, v, depth = u[readable], v[readable], depth[readable]
    expected = nearest[v * width + u]
    agrees = np.abs(depth - expected) <= np.maximum(s.depth_tolerance_m, expected * s.depth_tolerance_ratio)
    ratio = float(np.count_nonzero(agrees)) / len(depth)
    if ratio < s.min_agreement:
        return None
    offset = frame.position[list(BEARING_AXES)] - np.asarray(center, dtype=np.float64)[list(BEARING_AXES)]
    return CheckView(frame, np.stack((u[agrees], v[agrees]), axis=1), ratio, int(len(depth)), best[1],
                     float(np.linalg.norm(frame.position - center)), float(math.atan2(offset[1], offset[0])))


def select_views(candidates: Sequence[CheckView], limit: int) -> List[CheckView]:
    """Up to ``limit`` views: the best first, then greedily the one farthest in bearing from those chosen."""
    remaining = sorted(candidates, key=lambda view: (view.ratio, view.score), reverse=True)
    if not remaining:
        return []
    chosen = [remaining.pop(0)]
    while remaining and len(chosen) < int(limit):
        def spread(view):
            gaps = [abs((view.bearing - other.bearing + math.pi) % (2.0 * math.pi) - math.pi) for other in chosen]
            return (min(gaps), view.ratio, view.score)
        pick = max(remaining, key=spread)       # the first of equals, as a stable descending sort gives
        chosen.append(pick)
        remaining.remove(pick)
    return chosen


def outlined(view: CheckView, width_px: int) -> np.ndarray:
    """The view's frame with the convex hull of its agreeing pixels drawn in green."""
    import cv2

    image = np.ascontiguousarray(view.frame.rgb).copy()
    pixels = np.asarray(view.pixels, dtype=np.int32)
    if len(pixels) >= 3:
        cv2.polylines(image, [cv2.convexHull(pixels.reshape(-1, 1, 2))], True, (0, 255, 0), int(width_px), cv2.LINE_AA)
    else:
        for x, y in pixels:
            cv2.circle(image, (int(x), int(y)), 2, (0, 255, 0), -1)
    return image


class FinalCheck:
    """The pre-STOP check of one episode.

    Args:
        settings: Its constants.
        history: The episode's frames.
        recheck: ``recheck(rgb, class_name, threshold)`` -> detections with ``conf`` and a pixel ``xyxy``
            (``HttpDetector.recheck``; the detection service's ``/detect/recheck``).
        ask: ``ask(images)`` -> the model's answer word, lower case, or None (``ObjectVerifier.final_check``).
        class_name: The class the detector is asked for.
    """

    def __init__(self, settings: FinalCheckSettings, history: FrameHistory, recheck: Callable, ask: Callable,
                 class_name: str) -> None:
        self.settings, self.history, self.recheck, self.ask = settings, history, recheck, ask
        self.class_name = str(class_name)
        self.cooldown_until = -1
        self.attempted: Dict[int, Tuple[int, ...]] = {}
        self._boxes: Dict[int, List[Box]] = {}
        self.records: List[Dict[str, Any]] = []
        self.counts = dict.fromkeys(("passed", "vetoed", "removed", "cooldown_passes", "detector_errors"), 0)

    def allows_stop(self, step: int, memory, object_id: Optional[int]) -> bool:
        """Whether the STOP at the object numbered ``object_id`` may be called on this ``step``.

        A "False" answer removes the object from ``memory``; any outcome but
        a pass starts the cooldown.
        """
        s = self.settings
        if step <= self.cooldown_until:
            self.counts["cooldown_passes"] += 1
            return self._record(step, object_id, True, "cooldown_default_pass")
        obj = memory.object(object_id)
        track = None if obj is None else obj.labels.get(memory.target)
        if obj is None or track is None or track.is_empty:
            return self._veto(step, object_id, "missing_target_cloud")
        points = voxel_points(track.keys, memory.settings.voxel_size_m)
        if len(points) > s.max_points:
            points = points[np.linspace(0, len(points) - 1, s.max_points).astype(np.int32)]
        center = np.asarray(obj.center if obj.center is not None else points.mean(axis=0), dtype=np.float64)
        candidates, scanned = [], 0
        for frame in self.history.frames():
            if not s.min_range_m <= float(np.linalg.norm(frame.position - center)) <= s.max_range_m:
                continue
            projection = projected_pixels(frame, points, s)
            if projection is None:
                continue
            scanned += 1                      # the geometric prefilter spares the detector the frames without the cloud
            boxes = self._detections(frame)
            view = None if boxes is None else depth_matched_view(frame, projection, boxes, center, s)
            if view is not None:
                candidates.append(view)
        views = select_views(candidates, s.max_views)
        signature = tuple(view.frame.image_id for view in views)
        detail = {"frames_scanned": scanned, "candidates": len(candidates), "image_ids": list(signature)}
        if not views or signature == self.attempted.get(int(obj.id)):
            return self._veto(step, obj.id, "no_depth_matched_views" if not views else "same_views_already_checked",
                              **detail)
        self.attempted[int(obj.id)] = signature
        answer = self.ask([outlined(view, s.outline_px) for view in views])
        detail["views"] = [{"image_id": view.frame.image_id, "distance_m": round(view.distance, 3),
                            "agreement": round(view.ratio, 4), "compared_pixels": view.compared,
                            "detector_score": round(view.score, 4)} for view in views]
        if answer in PASSING:
            self.counts["passed"] += 1
            return self._record(step, obj.id, True, answer, **detail)
        removed = answer == "false" and memory.remove_object(obj.id)
        self.counts["removed"] += int(bool(removed))
        return self._veto(step, obj.id, answer or "invalid_response", object_removed=bool(removed), **detail)

    def _detections(self, frame: StoredFrame) -> Optional[List[Box]]:
        """The target's boxes on ``frame``, asked once; None when the detector did not answer for it."""
        if frame.image_id not in self._boxes:
            try:
                found = self.recheck(frame.rgb, self.class_name, self.settings.detector_threshold)
            except Exception as exc:  # the detector service, as in the perception cycle
                if isinstance(exc, ObjNavInternalError) and not isinstance(exc.__cause__, RECOVERABLE_DETECTOR_CAUSES):
                    raise             # identity drift ends the run
                self.counts["detector_errors"] += 1
                return None
            self._boxes[frame.image_id] = [(tuple(float(v) for v in d.xyxy), float(d.conf)) for d in found]
        return self._boxes[frame.image_id]

    def _veto(self, step: int, object_id, reason: str, **detail) -> bool:
        self.cooldown_until = int(step) + self.settings.cooldown_steps
        self.counts["vetoed"] += 1
        return self._record(step, object_id, False, reason, cooldown_until=self.cooldown_until, **detail)

    def _record(self, step: int, object_id, allowed: bool, result: str, **detail) -> bool:
        self.records.append(dict(detail, step=int(step), object_id=None if object_id is None else int(object_id),
                                 stop_allowed=bool(allowed), result=str(result)))
        return allowed

    def diagnostics(self) -> Dict[str, Any]:
        return {"enabled": self.settings.enabled, "counts": dict(self.counts), "cooldown_until": self.cooldown_until,
                "frames_redetected": len(self._boxes), "records": self.records[-20:]}
