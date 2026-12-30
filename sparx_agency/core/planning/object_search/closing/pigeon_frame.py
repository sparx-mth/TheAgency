"""What one frame gives the PIGEON closing: world points, the target's masked boxes, the floor to stand on.

Three adapters between the policy's own perception and map and the fused
object memory (``core/mapping/objects/pointcloud_fusion``), which knows
neither:

* :func:`frame_cloud` -- the depth frame as world points per pixel. PIGEON
  reads a hole as "far" and a reading beyond 95 % of the sensor's range as
  out of range (``mapping/obstacle_map.py`` lines 471-485); here an
  unmeasured pixel is simply not measured.
* :func:`target_detections` -- the frame's boxes of the target at or above
  PIGEON's score threshold, each with the segmenter's mask, in upstream's
  order (top of the image first). A frame the detector or the segmenter did
  not answer for is no evidence at all, and is reported as such (None), so
  that the memory does not count it as "the target was not detected".
* :func:`floor_grid` -- the observed map as the memory's floor: explored is
  floor observed free with room for the body, steppable is such floor joined
  to the agent (``world_model/standing_floor.py``). No simulator geometry.

numpy; Python 3.8 syntax.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from sparx_agency.core.mapping.objects.pointcloud_fusion.extraction import FrameCloud
from sparx_agency.core.mapping.objects.pointcloud_fusion.viewpoints import FloorGrid
from sparx_agency.core.planning.object_search.world_model.standing_floor import obstacle_skirt, standing_floor
from sparx_agency.core.planning.objnav.camera_geometry import world_T_camera_optical

#: The perception cycle's words for a frame a service did not answer (``perception/cycle.py``).
_UNANSWERED = ("skipped", "failed")


def frame_cloud(obs, out_of_range_fraction: float) -> FrameCloud:
    """The observation's depth as world points, with the pixels measured and the ones inside the trusted range."""
    camera, k = obs.camera, obs.camera.intrinsics
    depth = np.asarray(obs.depth_m, dtype=np.float64)
    measured = np.isfinite(depth) & (depth > camera.min_depth_m) & (depth < camera.max_depth_m)
    in_range = measured & (depth <= float(out_of_range_fraction) * camera.max_depth_m)
    d = np.where(measured, depth, 0.0)
    v, u = np.indices(depth.shape, dtype=np.float64)
    optical = np.stack(((u - k.cx) / k.fx * d, (v - k.cy) / k.fy * d, d), axis=-1)
    transform = world_T_camera_optical(obs.pose, camera)
    points = optical.dot(transform[:3, :3].T) + transform[:3, 3]
    return FrameCloud(points, measured, in_range, transform[:3, 3].copy())


def target_detections(policy, obs, threshold: float, *, top_first=True) -> Optional[List[Tuple[np.ndarray, float, Any]]]:
    """``(mask, confidence, detection)`` of the frame's target boxes, or None when the frame is no evidence.

    Args:
        policy: The search policy; its perception cycle has observed ``obs``.
        obs: The frame.
        threshold: PIGEON's score threshold; a box below it is not fused.

    Returns:
        The target's boxes at or above ``threshold`` with their masks, top
        of the image first; an empty list when the detector answered and
        found none; None when the detector or the segmenter did not answer
        for this frame, or a target box was left without a mask.
    """
    cycle = policy.perception
    if cycle.step != obs.step or any(word in cycle.detector_evidence for word in _UNANSWERED):
        return None
    if any(word in cycle.segmenter_evidence for word in _UNANSWERED):
        return None
    masks = cycle.masks or {}
    out = []
    for detection in cycle.detections:
        if not policy.target.accepts(detection.cls) or detection.conf < threshold:
            continue
        mask = masks.get(detection)
        if mask is None:
            return None
        out.append((np.asarray(mask), float(detection.conf), detection))
    if top_first:
        out.sort(key=lambda row: float(row[2].xyxy[1]))
    return out


def note_sightings(sightings: Dict[int, Dict[str, Any]], detections, records, step: int) -> None:
    """Remember, per object of the memory, the detection it was last fused from (step, box, confidence).

    Args:
        sightings: Object id -> its last sighting; updated in place.
        detections: The frame's ``(mask, confidence, detection)`` rows, as :func:`target_detections` returns them.
        records: The memory's record of each row, in the same order (``FusedObjectMap.records``).
        step: The frame's step.
    """
    for (_, confidence, detection), record in zip(detections, records):
        seen = record.get("created_object_id", record.get("matched_object_id"))
        if seen is not None and record.get("status") in ("created", "merged"):
            sightings[int(seen)] = {"step": int(step), "bbox": [float(v) for v in detection.xyxy],
                                    "confidence": float(confidence)}


def floor_grid(policy, obs, world) -> FloorGrid:
    """The observed map as the floor viewpoints are placed on.

    Upstream reads three masks of its own obstacle map
    (``mapping/obstacle_map.py``): explored, steppable-explored and
    sight-blocked. That map is not ported; the same three are read from
    this method's occupancy grid. *Explored* is floor observed free with
    room for the body, *steppable* such floor joined to the agent, and
    *sight-blocked* the body-radius skirt of every observed obstacle. This
    grid keeps one obstacle layer (0.15 m to just over the body's height),
    not upstream's separate 0.78-0.88 m layer, so any observed obstacle
    blocks the view; and since a cell in an obstacle's skirt is not
    "explored" here either, the sight-blocked rule adds no stop the
    explored rule does not already make.
    """
    radius = float(policy.settings.body_radius_m)
    floor = standing_floor(world, (float(obs.pose.x), float(obs.pose.y)), radius)
    return FloorGrid(explored=floor.standable, steppable=floor.reachable, origin_x=float(world.origin_x),
                     origin_y=float(world.origin_y), resolution=float(world.resolution),
                     sight_blocked=obstacle_skirt(world, radius))

