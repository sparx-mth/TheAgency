"""Short-lived household object hypotheses. No annotations, global object pool or scene history."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional

import numpy as np

from sparx_agency.core.common.math.bbox import iou
from sparx_agency.core.mapping.objects.ascent_cloud import AscentCloud
from sparx_agency.core.planning.object_search.closing.ascent_verifier import MATCH_THRESHOLD, candidate_view
from sparx_agency.core.planning.objnav.camera_geometry import project_to_image


@dataclass
class Candidate:
    id: int
    anchor: np.ndarray  # fixed robust centre: a chain of adjacent boxes cannot walk the identity across a room
    cloud: AscentCloud = field(default_factory=AscentCloud)
    seen: int = -1
    bbox: tuple = ()
    view_xy: tuple = ()
    confidence: float = 0.0
    jpeg: Optional[bytes] = field(default=None, repr=False)
    support: Optional[np.ndarray] = field(default=None, repr=False)
    checked: int = -1             # capture step, NOT the step at which the stored view was queried
    score: Optional[float] = None
    rejected_views: int = 0
    trusted_views: int = 0
    confirmed: bool = False  # history only, never STOP permission
    dormant: bool = False
    retry_after: int = -1
    retired_from: Optional[tuple] = None

    @property
    def verified(self):
        return self.score is not None and self.score >= MATCH_THRESHOLD

    def invalidate(self):
        """Revoke permission, not the instance's votes or capture identity. O(1)."""
        self.score = None

    def suspend(self):
        """Keep only a local footprint for association; no old goal or image. O(points)."""
        recent = np.rint(self.support[:, :2] * self.cloud.pixels_per_m).astype(np.int64)
        footprint = self.cloud.marked.intersection(map(tuple, recent))
        self.cloud = AscentCloud()
        self.cloud.marked = footprint
        self.jpeg = self.support = None
        self.dormant = True
        self.invalidate()

    def select(self, origin, tolerance):
        """Require older steering and terminal points to agree with the verifier's surface. O(points)."""
        selection = self.cloud.select(origin)
        if selection is None:
            return None
        for point, source in ((self.cloud.terminal_xyz, self.cloud.terminal_source),
                              (selection[0], self.cloud.goal_source)):
            if not source or source['track_id'] != self.id or self.support is None:
                raise ValueError('ASCENT cloud has no owning candidate view')
            if source['step'] != self.seen:
                delta = self.support[:, :len(point)] - point
                if np.min(np.einsum('ij,ij->i', delta, delta)) > tolerance ** 2:
                    return self.cloud.select(origin, only_step=self.seen)
        return selection


class AscentTracks:
    """One association bank per floor. Only the chosen track supplies a goal and a range."""
    association_m = 0.45
    surface_m = 0.2  # same scale as one connected DBSCAN neighborhood
    continuity_steps = 2
    max_gap = 6
    cooldown = 16

    def __init__(self):
        self.tracks = {}
        self.next_id = 1
        self.relook_xy = None

    def expire(self, step):
        for key, t in list(self.tracks.items()):
            if t.retired_from is not None:
                continue
            age = step - t.seen
            if age > self.cooldown:
                del self.tracks[key]
            elif age > self.max_gap and not t.dormant:
                if t.confirmed and t.trusted_views >= 2 and not t.rejected_views:
                    t.suspend()
                else:
                    del self.tracks[key]
            elif not t.dormant:
                t.cloud.forget_before(step - self.max_gap)

    def _associate(self, centre, obs, box):
        near = [(float(np.linalg.norm(t.anchor - centre)), t) for t in self.tracks.values()]
        for distance, t in sorted(near, key=lambda pair: (pair[0], pair[1].id)):
            if distance > self.association_m:
                break
            if t.dormant and distance > self.surface_m:
                continue
            pixels, z = project_to_image(t.anchor[None, :], obs.camera, obs.pose)
            u, v = pixels[0]
            if z[0] <= 0 or not (box[0] <= u < box[2] and box[1] <= v < box[3]):
                continue
            if t.seen != obs.step or (distance <= .15 and iou(t.bbox, box) >= .85):
                return t
        return None

    def admit(self, obs, detection, cluster, record, *, mask=None):
        points, provisional, origin = cluster
        centre = np.median(points, axis=0)
        box = tuple(map(float, detection.xyxy))
        t = self._associate(centre, obs, box)
        if 'requires_track' in record and (t is None or t.id != record['requires_track']
                or t.retired_from is not None or not t.cloud.trusted
                or np.linalg.norm(points - t.anchor, axis=1).min() > self.surface_m):
            record.update(drop='unlocalized_alias')
            return
        if t is None:
            t = Candidate(self.next_id, centre)
        if t.retired_from is not None:
            if t.retry_after > obs.step or math.dist(t.retired_from, (obs.pose.x, obs.pose.y)) < .5:
                record.update(track_id=t.id, drop="candidate_cooldown")
                return
            # A real new viewpoint may repair a retirement. Don't spend the retry
            # or clear negative evidence if this mask fails cloud admission.
            t = Candidate(t.id, centre)
        if t.seen == obs.step:
            record.update(track_id=t.id, drop="duplicate_view")
            return
        source = {"step": int(obs.step), "bbox": box, "track_id": t.id, "label": detection.cls,
                  "branch": record.get('branch', 'unspecified'), "score": float(detection.conf)}
        if not t.cloud.add(points, provisional, origin, source=source):
            record.update(drop="cloud_" + t.cloud.last_admission)
            if t.cloud.last_admission != 'refinement_range' or not (t.cloud.trusted or t.cloud.provisional):
                return
            record['admission'] = 'associated_view_only'
        else:
            record['admission'] = 'admitted'
            t.trusted_views += int(not provisional.all())
        if t.dormant:
            t.dormant = False
            record['reacquired'] = True
        if t.id not in self.tracks:
            self.next_id += 1
        self.tracks[t.id] = t
        t.seen, t.bbox, t.confidence = int(obs.step), box, float(detection.conf)
        t.view_xy = float(obs.pose.x), float(obs.pose.y)
        t.jpeg, t.support = candidate_view(obs.rgb, box, mask), points
        record.update(track_id=t.id, provisional_points=int(provisional.sum()))

    def choices(self, origin, step, current):
        choices = []
        for t in self.tracks.values():
            if t.retired_from is not None or t.dormant or step - t.seen > self.max_gap:
                continue
            selected = t.select(origin, self.surface_m)
            if selected is not None:
                xy, distance = selected
                # Do not switch a verified approach on one flicker; beyond that grace a
                # real new sighting beats a stale goal and must earn a new verdict.
                keep = t is current and t.verified and step - t.seen <= self.continuity_steps and step - t.checked <= self.max_gap
                rank = (not keep, t.seen != step, t is not current, not bool(t.cloud.trusted), distance, -t.confidence, t.id)
                choices.append((rank, t, xy, distance))
        return min(choices, key=lambda c: c[0])[1:] if choices else None

    def retire(self, track, step, xy):
        track.cloud.suppress()  # only this candidate; other objects on the floor survive
        track.invalidate()
        track.jpeg = track.support = None
        track.retry_after = step + self.cooldown
        track.retired_from = xy
