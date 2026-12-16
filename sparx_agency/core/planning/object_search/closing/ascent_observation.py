"""One MP3D mask to one world cloud: ASCENT's erosion, sampling, DBSCAN and edge test."""
from __future__ import annotations

from collections import Counter
import math

import numpy as np

from sparx_agency.core.common.math.bbox import clip_xyxy, iou
from sparx_agency.core.mapping.detection.ascent_vocabulary import (
    AGREEMENT_IOU, AGREEMENT_LABELS, BENCH_QUERY, OPEN_SCORE)
from sparx_agency.core.mapping.objects.pointcloud_fusion.clustering import largest_dbscan_cluster
from sparx_agency.core.mapping.objects.pointcloud_fusion.extraction import erode
from sparx_agency.core.mapping.objects.pointcloud_fusion.voxels import random_subset
from sparx_agency.core.planning.object_search.closing.ascent_tracks import AscentTracks
from sparx_agency.core.planning.object_search.perception.cycle import PerBoxTargetStairCycle
from sparx_agency.core.planning.objnav.camera_geometry import backproject_depth, project_to_image, world_T_camera_optical


__all__ = ["AscentPerception", "add_mask", "at_image_edge"]


class AscentPerception(PerBoxTargetStairCycle):
    def _detections(self, detections):
        raw = tuple(detections)
        kept = super()._detections(raw)
        discarded = Counter(d.cls for d in raw) - Counter(d.cls for d in kept)
        self.scope_drops = self.step, dict(discarded)
        self.counts['label_filtered'] += sum(discarded.values())
        return kept

    def diagnostics(self):
        step, dropped = getattr(self, 'scope_drops', (None, {}))
        return dict(super().diagnostics(), label_filtered=dropped if step == self.step else {})


def at_image_edge(mask):
    """The original mask rectangle must lie wholly in an outer third *and* reach the outer 5%."""
    columns = np.flatnonzero(np.any(mask, axis=0))
    if not len(columns):
        return False
    width = mask.shape[1]
    left, right = columns[0], columns[-1] + 1
    return bool((right <= width // 3 and left <= int(0.05 * width)) or
                (left >= 2 * (width // 3) and right >= int(0.95 * width)))


def owned_mask(mask, box, shape, record):
    """Clip SAM's potentially larger component to its own XYXY prompt. O(pixels)."""
    if mask is None:
        return None
    if mask.shape != shape:
        raise ValueError('ASCENT mask and depth must be pixel aligned')
    h, w = shape
    x0, y0, x1, y1 = clip_xyxy(box, w, h)
    region = np.s_[math.floor(y0):math.ceil(y1), math.floor(x0):math.ceil(x1)]
    owned = np.zeros(shape, dtype=bool)
    owned[region] = mask[region]
    record['outside_box_px'] = int(np.count_nonzero(mask) - np.count_nonzero(owned))
    if not owned.any() and record['outside_box_px']:
        record['drop'] = 'mask_disjoint'
    return owned


def mask_cluster(obs, mask, rng, record):
    """Return measured points and their reliability, or record the first failed stage."""
    if mask is None:
        record["drop"] = "mask_missing"
        return None
    inner = erode(mask, 5)
    record.update(mask_px=int(np.count_nonzero(mask)), eroded_px=int(np.count_nonzero(inner)))
    if not record["eroded_px"]:
        record.setdefault("drop", "mask_erosion")
        return None
    # Hole fill is useful to the occupancy map, but a neighbor's interpolated
    # depth is not a measured target surface, even inside a confident mask.
    if obs.depth_filled is not None:
        record['filled_px'] = int(np.count_nonzero(inner & obs.depth_filled))
        inner &= ~obs.depth_filled
    depth = np.where(inner, obs.depth_m, np.nan)
    world = backproject_depth(depth, obs.camera, obs.pose)
    record["depth_points"] = len(world)
    if not len(world):
        record["drop"] = "depth"
        return None
    points = largest_dbscan_cluster(random_subset(world, 5000, rng), eps_m=AscentTracks.surface_m,
                                    min_samples=100, first_seed=True)
    record["cluster_points"] = len(points)
    if not len(points):
        record["drop"] = "clustering"
        return None
    transform = world_T_camera_optical(obs.pose, obs.camera)
    origin = transform[:3, 3]
    # Optical Z, not slant range or distance to the world origin.
    forward = (points - origin) @ transform[:3, 2]
    provisional = (forward > 0.95 * obs.camera.max_depth_m) | at_image_edge(mask)
    return points, provisional, origin


def add_mask(cloud, obs, mask, rng):
    """Single-cloud adapter for geometry tests; no box-depth fallback."""
    cluster = mask_cluster(obs, mask, rng, {})
    return cluster is not None and cloud.add(*cluster)


def range_visibility(obs, point):
    """Reproject one measured point; only valid unfilled depth can refute it. O(1)."""
    pixels, depth = project_to_image(np.asarray([point]), obs.camera, obs.pose)
    expected = depth[0]
    camera = obs.camera
    if not camera.min_depth_m < expected < camera.max_depth_m:
        return 'unknown'
    u, v = np.rint(pixels[0]).astype(int)
    h, w = obs.depth_m.shape
    if not (1 <= u < w - 1 and 1 <= v < h - 1):
        return 'unknown'
    patch = np.s_[v-1:v+2, u-1:u+2]
    samples = obs.depth_m[patch]
    valid = (samples > camera.min_depth_m) & (samples < camera.max_depth_m)
    if obs.depth_filled is not None:
        valid &= ~obs.depth_filled[patch]
    delta = samples[valid] - expected
    if np.count_nonzero(delta > AscentTracks.surface_m) >= 5:
        return 'contradicted'
    if np.count_nonzero(delta < -AscentTracks.surface_m) >= 5:
        return 'occluded'
    return 'supported' if np.count_nonzero(np.abs(delta) <= AscentTracks.surface_m) >= 5 else 'unknown'


def _accepted(closing, detection, gate, record):
    """A secondary route requires explicit agreement on this very detection. O(1)."""
    if record['branch'] != 'agreement':
        return detection.conf >= closing.threshold
    p = closing.policy
    category = p.target.category
    pair = gate.get('agreement') or {}
    names = BENCH_QUERY if category == 'seating' else ('sink',)
    partner = pair.get('open_bbox')
    return (category in AGREEMENT_LABELS and getattr(p, 'ascent_agreement', 'off') in ('both', category)
            and pair.get('closed_label') == AGREEMENT_LABELS[category] and pair.get('open_label') in names
            and OPEN_SCORE <= pair.get('open_score', 0.) <= 1. and detection.conf >= OPEN_SCORE
            and math.isclose(pair.get('closed_score', -1.), detection.conf, abs_tol=1e-6)
            and tuple(pair.get('bbox', ())) == record['bbox'] and partner is not None and len(partner) == 4
            and iou(record['bbox'], partner) >= AGREEMENT_IOU)


def _needs_anchor(record, shape):
    """A bare 'photograph' covering all four borders can refer to the input image. O(1)."""
    h, w = shape
    x0, y0, x1, y1 = record['bbox']
    return (record['branch'] == 'photograph_alias' and x0 <= .05 * w and y0 <= .05 * h
            and x1 >= .95 * w and y1 >= .95 * h)


def observe_boxes(closing, obs, origin):
    """The strongest unplaceable target box, if any. An unanswered service is not negative evidence."""
    p, bank, trace = closing.policy, closing.bank, closing.trace
    cycle = p.perception
    if cycle.step != obs.step or any(k in cycle.detector_evidence for k in ("skipped", "failed")):
        trace["boxes_status"] = "detector_unanswered"
        closing.counts["blind_frames"] += 1
        return None
    missing, unplaced, admitted = False, [], {}
    gate = cycle.detector_evidence.get('goal_filter', {}).get(p.target.category, {})
    sources = iter(gate.get('sources', ()))
    for d in cycle.detections:
        record = {"bbox": tuple(map(float, d.xyxy)), "label": d.cls, "score": float(d.conf)}
        trace["boxes"].append(record)
        if not p.target.accepts(d.cls):
            record["drop"] = "label"
            closing.counts['label'] += 1
            continue
        record['branch'] = next(sources, 'unspecified')
        needs_anchor = _needs_anchor(record, obs.depth_m.shape)
        if not _accepted(closing, d, gate, record):
            record["drop"] = "threshold"
        elif needs_anchor and closing.track is None:
            record['drop'] = 'unlocalized_alias'
        else:
            if needs_anchor:
                record['requires_track'] = closing.track.id
            mask = owned_mask((cycle.masks or {}).get(d), d.xyxy, obs.depth_m.shape, record)
            missing |= mask is None
            cluster = mask_cluster(obs, mask, closing.rng, record)
            if cluster is not None:
                bank.admit(obs, d, cluster, record, mask=mask)
                if record.get("admission") == "admitted":
                    admitted[record["track_id"]] = (d, record)
            if 'requires_track' not in record and record.get("drop") in (
                    "mask_missing", "mask_erosion", "depth", "clustering", "cloud_first_sighting_range"):
                unplaced.append(d)
        closing.counts[record.get("drop", "cloud_admitted")] += 1
    trace["boxes_status"] = "mask_missing" if missing else "answered"
    if missing:
        closing.counts["blind_frames"] += 1
    else:
        k = obs.camera.intrinsics
        for t in bank.tracks.values():
            before = len(t.cloud.provisional)
            t.cloud.prune(origin, obs.pose.yaw, 2 * math.atan(k.width / (2 * k.fx)), obs.camera.max_depth_m)
            if before != len(t.cloud.provisional):
                trace.setdefault("pruned", {})[str(t.id)] = before - len(t.cloud.provisional)
                closing.counts["provisional_pruned"] += before - len(t.cloud.provisional)
                if not (t.cloud.trusted or t.cloud.provisional) and t.id in admitted:
                    d, record = admitted[t.id]
                    record["drop"] = "cloud_pruned"
                    unplaced.append(d)
    return max(unplaced, key=lambda d: d.conf) if unplaced else None
