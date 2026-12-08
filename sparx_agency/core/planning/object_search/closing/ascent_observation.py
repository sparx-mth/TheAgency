"""One MP3D mask to one world cloud: ASCENT's erosion, sampling, DBSCAN and edge test."""
from __future__ import annotations

import numpy as np

from sparx_agency.core.mapping.objects.pointcloud_fusion.clustering import largest_dbscan_cluster
from sparx_agency.core.mapping.objects.pointcloud_fusion.extraction import erode
from sparx_agency.core.mapping.objects.pointcloud_fusion.voxels import random_subset
from sparx_agency.core.planning.object_search.perception.cycle import TargetStairCycle
from sparx_agency.core.planning.objnav.camera_geometry import backproject_depth, world_T_camera_optical


class AscentPerception(TargetStairCycle):
    """The service already filtered by category and branch; mask its boxes individually."""

    def _deduplicated(self, raw):
        return tuple(raw)


def at_image_edge(mask):
    """The original mask rectangle must lie wholly in an outer third *and* reach the outer 5%."""
    columns = np.flatnonzero(np.any(mask, axis=0))
    if not len(columns):
        return False
    width = mask.shape[1]
    left, right = columns[0], columns[-1] + 1
    return bool((right <= width // 3 and left <= int(0.05 * width)) or
                (left >= 2 * (width // 3) and right >= int(0.95 * width)))


def add_mask(cloud, obs, mask, rng):
    """Only actual metric depth, in the capture camera's pose. No bbox-depth fallback."""
    depth = np.where(erode(mask, 5), obs.depth_m, np.nan)
    world = backproject_depth(depth, obs.camera, obs.pose)
    points = largest_dbscan_cluster(random_subset(world, 5000, rng), eps_m=0.2, min_samples=100)
    transform = world_T_camera_optical(obs.pose, obs.camera)
    origin = transform[:3, 3]
    # Optical Z, not slant range or distance to the world origin.
    forward = (points - origin) @ transform[:3, 2]
    provisional = (forward > 0.95 * obs.camera.max_depth_m) | at_image_edge(mask)
    return cloud.add(points, provisional, origin)
