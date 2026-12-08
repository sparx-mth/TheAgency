"""From one detection's mask and one depth frame to a cloud that can be fused.

PIGEON's ``FusionPointCloudMap._extract_object_cloud``: the mask is eroded
(a mask's rim is where the object ends and the wall behind it begins), the
pixels beyond the trusted depth range are dropped and the mask is refused
when too little of it is left, the remaining pixels' world points are cut to
a bounded number, cleaned to their largest DBSCAN cluster, cut again and
voxelised. A sparse sample of the whole frame -- the "scene cloud" -- is kept
beside it for the tests that ask whether an object is in view.

The frame arrives as world points per pixel (:class:`FrameCloud`): turning a
depth image and a camera pose into those is the caller's, which knows the
camera.

numpy and scipy; Python 3.8 syntax.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import ndimage

from sparx_agency.core.mapping.objects.pointcloud_fusion.clustering import largest_dbscan_cluster
from sparx_agency.core.mapping.objects.pointcloud_fusion.settings import FusionSettings
from sparx_agency.core.mapping.objects.pointcloud_fusion.tracks import LabelTrack
from sparx_agency.core.mapping.objects.pointcloud_fusion.voxels import random_subset, voxel_keys

_SQUARE = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class FrameCloud:
    """One depth frame as world points.

    Attributes:
        points: ``(H, W, 3)`` world coordinates of every pixel's reading,
            metres, z up. The value at an unmeasured pixel is never read.
        measured: ``(H, W)`` bool -- the pixel holds a reading inside the
            sensor's range.
        in_range: ``(H, W)`` bool -- measured, and no farther than the
            trusted share of the range (``FusionSettings.out_of_range_fraction``).
        position: ``(3,)`` the camera's position in the world.
    """

    points: np.ndarray
    measured: np.ndarray
    in_range: np.ndarray
    position: np.ndarray

    def __post_init__(self) -> None:
        shape = np.shape(self.measured)
        if (np.shape(self.points) != shape + (3,) or np.shape(self.in_range) != shape
                or np.shape(self.position) != (3,)):
            raise ValueError("FrameCloud needs (H, W, 3) points, two (H, W) masks and a (3,) position")


def erode(mask: np.ndarray, iterations: int) -> np.ndarray:
    """``iterations`` 3x3 erosions; the frame's border does not erode the mask (as ``cv2.erode`` defaults)."""
    mask = np.asarray(mask) > 0
    if int(iterations) < 1:
        return mask
    return ndimage.binary_erosion(mask, structure=_SQUARE, iterations=int(iterations), border_value=1)


def depth_supported(mask: np.ndarray, in_range: np.ndarray, settings: FusionSettings) -> Optional[np.ndarray]:
    """The part of ``mask`` inside the trusted depth range, or None when the mask is too small or mostly beyond it."""
    original = int(np.count_nonzero(mask))
    if original < settings.min_in_range_pixels:
        return None
    kept = mask & in_range
    count = int(np.count_nonzero(kept))
    if count < settings.min_in_range_pixels or count / float(original) < settings.min_in_range_ratio:
        return None
    return kept


def detection_track(frame: FrameCloud, mask: np.ndarray, confidence: float, settings: FusionSettings,
                    rng: np.random.Generator) -> Tuple[Optional[LabelTrack], Dict[str, Any]]:
    """The fusable evidence of one detection, and a record of what happened to it.

    Args:
        frame: The frame the mask was computed on.
        mask: ``(H, W)`` mask of the detection (any dtype; non-zero is the object).
        confidence: The detector's confidence.
        settings: The memory's constants.
        rng: Source of the two random subsamples.

    Returns:
        ``(track, record)``. ``track`` is None when the mask does not survive
        (``record["status"]`` says why: ``too_few_in_range_pixels`` or
        ``empty_projected_cloud``); otherwise its ``volume`` is the cluster's
        size and ``record["status"]`` is ``projected``.
    """
    raw = np.asarray(mask) > 0
    if raw.shape != frame.measured.shape:
        raise ValueError("mask shape %s does not match the frame %s" % (raw.shape, frame.measured.shape))
    record: Dict[str, Any] = {"confidence": float(confidence), "raw_mask_pixels": int(np.count_nonzero(raw))}
    kept = depth_supported(erode(raw, settings.erosion_iterations), frame.in_range, settings)
    if kept is None:
        record["status"] = "too_few_in_range_pixels"
        return None, record
    record["projected_mask_pixels"] = int(np.count_nonzero(kept))
    cloud = random_subset(frame.points[kept], settings.pre_cluster_factor * settings.max_detection_points, rng)
    cloud = largest_dbscan_cluster(cloud, settings.dbscan_eps_m, settings.dbscan_min_samples)
    volume = len(cloud)
    record["projected_cloud_points"] = int(volume)
    if volume == 0:
        record["status"] = "empty_projected_cloud"
        return None, record
    cloud = random_subset(cloud, settings.max_detection_points, rng)
    record.update(status="projected", centroid_xyz=[float(v) for v in cloud.mean(axis=0)])
    return LabelTrack(volume=int(volume), confidence=float(confidence),
                      keys=voxel_keys(cloud, settings.voxel_size_m)), record


def scene_keys(frame: FrameCloud, settings: FusionSettings, rng: np.random.Generator) -> np.ndarray:
    """The voxels of a sparse sample of the frame: what the camera measured this step.

    ``scene_cloud_points`` pixels are drawn from the WHOLE frame, as upstream
    does, and the unmeasured ones among them dropped -- upstream places those
    at the range limit, where they stand for nothing.
    """
    height, width = frame.measured.shape
    total = height * width
    count = min(int(settings.scene_cloud_points), total)
    flat = rng.choice(total, count, replace=False) if count < total else np.arange(total)
    flat = flat[frame.measured.reshape(-1)[flat]]
    return voxel_keys(frame.points.reshape(-1, 3)[flat], settings.voxel_size_m)
