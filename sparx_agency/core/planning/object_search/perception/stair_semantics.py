"""Independent ASCENT stair masks and signed, rolling BEV evidence. Proposals never imply support."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import math
import time

import cv2
import numpy as np

from sparx_agency.core.mapping.detection.ascent_vocabulary import STAIR_SCORE
from sparx_agency.core.planning.object_search.interfaces import RECOVERABLE_SEGMENTER_CAUSES, Segmenter, StairSegmenter
from sparx_agency.core.planning.object_search.multifloor.records import StairEvidence
from sparx_agency.core.planning.object_search.multifloor.settings import InspectionSettings
from sparx_agency.core.planning.object_search.perception.target_prompts import STAIR_LABELS
from sparx_agency.core.planning.objnav.camera_geometry import backproject_depth, world_T_camera_optical
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError


def normalized_depth(obs):
    d, camera = obs.depth_m, obs.camera
    measured = np.isfinite(d) & (d > camera.min_depth_m) & (d < camera.max_depth_m)
    if obs.depth_filled is not None:
        measured &= ~obs.depth_filled
    n = np.clip((d - camera.min_depth_m) / (camera.max_depth_m - camera.min_depth_m), 0., 1.)
    return np.nan_to_num(n, nan=1.).astype(np.float32), measured


def geometry_observation(obs):
    if obs.depth_filled is None:
        return obs
    return replace(obs, depth_m=np.where(obs.depth_filled, np.nan, obs.depth_m))


def inverted_depth(obs, normalized, measured):
    """Pinned zero-contour rule, applied solely to the proposal copy."""
    proposal = np.where(measured | np.isposinf(obs.depth_m), normalized, 0.)
    contours, _ = cv2.findContours((proposal == 0).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) < 100000:
            cv2.drawContours(proposal, [contour], 0, 1., -1)
    return obs.camera.max_depth_m - proposal * (obs.camera.max_depth_m - obs.camera.min_depth_m)


def _inverted_points(obs, synthetic, plane):
    v, u = np.nonzero(synthetic < 2.)
    d, k = synthetic[v, u], obs.camera.intrinsics
    optical = np.column_stack(((u - k.cx) * d / k.fx, (v - k.cy) * d / k.fy, d))
    transform = world_T_camera_optical(obs.pose, obs.camera)
    points = optical @ transform[:3, :3].T + transform[:3, 3]
    return points[points[:, 2] < plane]


@dataclass(frozen=True)
class EvidenceGrid:
    origin: tuple
    width: int
    height: int
    r: float = .05

    def cells(self, points):
        x, y = np.floor((points[:, :2] - self.origin) / self.r).astype(np.int64).T
        valid = (x >= 0) & (x < self.width) & (y >= 0) & (y < self.height)
        return frozenset(np.unique(y[valid] * self.width + x[valid]).tolist())

    def positions(self, cells):
        y, x = np.divmod(np.fromiter(cells, dtype=np.int64), self.width)
        return self.origin + (np.column_stack((x, y)) + .5) * self.r

    def components(self, cells, radius, minimum=10, *, raw=False):
        if not cells or not raw and len(cells) <= 20:
            return []
        y, x = np.divmod(np.fromiter(cells, dtype=np.int64), self.width)
        size = max(1, int(2 * radius / self.r)) | 1
        x0, y0 = max(0, x.min() - size), max(0, y.min() - size)
        shape = min(self.height, y.max() + size + 1) - y0, min(self.width, x.max() + size + 1) - x0
        mask = np.zeros(shape, np.uint8)
        mask[y - y0, x - x0] = 1
        if not raw:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        result = []
        for i in range(1, n):
            x1, y1, w, h, area = stats[i]
            if raw or area >= minimum:
                yy, xx = np.nonzero(labels[y1:y1+h, x1:x1+w] == i)
                result.append(frozenset(((yy + y0 + y1) * self.width + xx + x0 + x1).tolist()))
        return sorted(result, key=lambda group: (-len(group), min(group)))


class StairPerception:
    """One frame per step. The SAM client, backoffs and mask ownership are not the target cycle's."""
    def __init__(self, rednet: StairSegmenter, sam: Segmenter, grid: EvidenceGrid, radius=.18,
                 settings=InspectionSettings()):
        self.rednet, self.sam, self.grid = rednet, sam, grid
        self.radius, self.settings = radius, settings
        self.step = -1
        self.counts, self.failures, self.until = Counter(), Counter(), Counter()
        self.layers = defaultdict(dict)
        self.suppressed = defaultdict(set)
        self.reference = {}
        self.evidence = ()
        self.latencies = defaultdict(list)

    def _call(self, service, request, count=1):
        if self.step < self.until[service]:
            self.counts[service + "_skipped"] += 1
            self.status[service] = "backoff"
            return None
        self.counts[service + "_calls"] += 1
        start = time.monotonic()
        try:
            result = request()
            masks = [result] if service == "rednet" else result
            if len(masks) != count or any(not isinstance(m, np.ndarray) or m.shape != self.measured.shape
                                          or m.dtype != np.bool_ for m in masks):
                raise ValueError("misaligned stair masks")
        except (ObjNavInternalError, OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            if isinstance(exc, ObjNavInternalError) and not isinstance(exc.__cause__, RECOVERABLE_SEGMENTER_CAUSES):
                raise
            self.until[service] = self.step + 25 * 2 ** min(3, self.failures[service])
            self.failures[service] += 1
            self.counts[service + "_failures"] += 1
            self.status[service] = "failed:" + type(exc).__name__
            return None
        finally:
            self.latencies[service].append((time.monotonic() - start) * 1000.)
        self.failures[service] = self.until[service] = 0
        self.status[service] = "answered"
        return result

    @property
    def answered(self):
        return (self.status["detector"] == self.status["rednet"] == "answered"
                and self.status["sam"] in ("not_requested", "answered")
                and self.step >= self.until["stair_sam"] and self.measured.any())

    def _fuse(self, obs, raw):
        boxes = [(i, d) for i, d in enumerate(raw)
                 if d.cls in STAIR_LABELS and d.conf >= max(STAIR_SCORE, self.settings.box_fraction)]
        self.boxes, self.masks = [], {}
        self.red = self._call("rednet", lambda: self.rednet.stairs(obs.step, obs.rgb, self.normalized))
        self.receipt = getattr(self.rednet, "last_receipt", None) if self.red is not None else None
        self.upper_pixels = int(self.red[:len(self.red)//2].sum()) if self.red is not None else 0
        self.seed = np.zeros_like(self.measured)
        if not boxes:
            return {}
        masks = self._call("stair_sam", lambda: self.sam.segment(obs.rgb, [d.xyxy for _, d in boxes]), len(boxes))
        self.status["sam"] = self.status["stair_sam"]
        height, width = self.measured.shape
        ownership = {}
        for j, (index, detection) in enumerate(boxes):
            x, y, x1, y1 = detection.xyxy
            region = np.s_[max(0, math.floor(y)):min(height, max(0, math.ceil(y1))),
                           max(0, math.floor(x)):min(width, max(0, math.ceil(x1)))]
            pixels = self.red[region] if self.red is not None else None
            row = dict(index=index, xyxy=detection.xyxy, confidence=detection.conf,
                       fraction=float(pixels.mean()) if pixels is not None and pixels.size else None)
            self.boxes.append(row)
            if masks is None or self.red is None:
                continue
            self.masks[index] = masks[j]
            common = masks[j] & self.red
            row.update(sam_pixels=int(masks[j].sum()), intersection_pixels=int(common.sum()),
                       measured_pixels=int((common & self.measured).sum()))
            if self.red_count > self.settings.pixel_threshold and common.any():
                self.seed |= common
                ownership[index] = (detection, self._project(obs, common))
        return ownership

    @property
    def red_count(self):
        return None if self.red is None else int(self.red.sum())

    def _project(self, obs, mask):
        return self.grid.cells(backproject_depth(np.where(mask & self.measured, obs.depth_m, np.nan),
                                                 obs.camera, obs.pose))

    def observe(self, obs, cycle, floor_id, epoch, plane, *, committed_sign=None):
        if obs.step == self.step:
            return self.evidence
        if obs.step < self.step or cycle.step != obs.step:
            raise ObjNavInternalError("stair perception requires this step's scoped detector result")
        self.step, self.evidence, self.reference = obs.step, (), {}
        answered = not ({"failed", "skipped"} & cycle.detector_evidence.keys())
        self.status = dict(detector="answered" if answered else "unanswered", sam="not_requested")
        self.normalized, self.measured = normalized_depth(obs)
        ownership = self._fuse(obs, cycle.raw if answered else ())
        pose = obs.pose
        sign = -1 if pose.camera_pitch > 0 else 1
        self.points = backproject_depth(np.where(self.measured, obs.depth_m, np.nan), obs.camera, pose)
        self.inverted = None
        self.live = {}
        for key, layer in self.layers.items():
            for cell, last in list(layer.items()):
                if obs.step - last >= self.settings.history_actions:
                    del layer[cell]
        if committed_sign is not None or floor_id is None:
            self.status["tracking"] = committed_sign
            return ()
        self.live[sign, "semantic"] = frozenset().union(*(c for _, c in ownership.values()))
        if pose.camera_pitch >= 0:
            self.inverted = inverted_depth(obs, self.normalized, self.measured)
            self.live[-1, "inverted"] = self.grid.cells(_inverted_points(obs, self.inverted, plane))
            self.live[-1, "drop"] = self.grid.cells(self.points[self.points[:, 2] < plane - .20])
        for (direction, source), cells in self.live.items():
            self.layers[floor_id, direction, source].update(dict.fromkeys(cells, self.step))
        events = []
        for direction in (-1, 1):
            union = set()
            for source in ("semantic", "drop", "inverted"):
                cells = self.layers[floor_id, direction, source]
                union.update(cells)
                current = self.live.get((direction, source), frozenset())
                if not current:
                    continue
                components = self.grid.components(cells, self.radius, self.settings.min_component_cells)
                for component in components:
                    if not current.isdisjoint(component):
                        events.append(self._event(obs, floor_id, epoch, direction, source, component, ownership))
            retained = self.grid.components(union, self.radius, self.settings.min_component_cells)
            self.reference[direction] = retained
            if direction == -1 and not retained and union:
                largest = self.grid.components(union, self.radius, raw=True)[0]
                if any(not largest.isdisjoint(c) for (d, _), c in self.live.items() if d == -1):
                    events.append(self._event(obs, floor_id, epoch, -1, "inverted", largest, {}))
        self.evidence = tuple(events)
        return self.evidence

    def _event(self, obs, floor, epoch, sign, source, component, ownership):
        pose = obs.pose
        kwargs = {}
        if source == "semantic":
            owners = [i for i, (_, cells) in ownership.items() if not component.isdisjoint(cells)]
            best = min(owners, key=lambda i: (-ownership[i][0].conf, i))
            box = ownership[best][0]
            union = np.logical_or.reduce([self.masks[i] for i in owners])
            common = self.red & union
            denominator = int((union & self.measured).sum())
            measured = int((common & self.measured).sum())
            kwargs = dict(box_index=best, box_xyxy=box.xyxy, confidence=box.conf, sam_pixels=int(union.sum()),
                          intersection_pixels=int(common.sum()), measured_pixels=measured,
                          measured_cells=frozenset(component & self.layers[floor, sign, source].keys()),
                          overlap=measured / denominator if denominator else None)
        receipt = self.receipt
        return StairEvidence(obs.step, floor, epoch, sign, (pose.x, pose.y, pose.z), pose.yaw, pose.camera_pitch,
                             source, component, tuple(map(float, self.grid.positions(component).mean(axis=0))),
                             red_pixels=self.red_count, frame_status="answered" if self.answered else "unavailable",
                             service_receipt=receipt["request_sha256"] if receipt else None, **kwargs)
