"""Fuse object sightings from the whole fleet into one list of objects."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import List, Optional, Set

from sparx_agency.core.planning.exploration.fleet.messages import Detection


@dataclass
class FusedObject:
    label: str
    x: float
    y: float
    z: float
    confidence: float
    seen_by: Set[str] = field(default_factory=set)
    sightings: int = 0


class DetectionBoard:
    """Same label within `merge_radius_m` is one object; position is the
    confidence-weighted mean, confidence the best single sighting."""

    def __init__(self, merge_radius_m: float = 1.0):
        if not math.isfinite(merge_radius_m) or merge_radius_m <= 0:
            raise ValueError("merge_radius_m must be positive and finite")
        self.merge_radius_m = merge_radius_m
        self.objects: List[FusedObject] = []
        self._weights: List[float] = []

    def add(self, detection: Detection) -> FusedObject:
        index = self._nearest(detection)
        if index is None:
            self.objects.append(FusedObject(detection.label, detection.x, detection.y, detection.z,
                                            detection.confidence, {detection.drone_id}, 1))
            self._weights.append(detection.confidence)
            return self.objects[-1]
        fused, weight = self.objects[index], self._weights[index]
        total = weight + detection.confidence
        if total > 0:
            fused.x = (fused.x * weight + detection.x * detection.confidence) / total
            fused.y = (fused.y * weight + detection.y * detection.confidence) / total
            fused.z = (fused.z * weight + detection.z * detection.confidence) / total
        fused.confidence = max(fused.confidence, detection.confidence)
        fused.seen_by.add(detection.drone_id)
        fused.sightings += 1
        self._weights[index] = total
        return fused

    def found(self, label: str, min_confidence: float) -> List[FusedObject]:
        return [o for o in self.objects if o.label == label and o.confidence >= min_confidence]

    def _nearest(self, detection: Detection) -> Optional[int]:
        best, best_distance = None, self.merge_radius_m
        for index, fused in enumerate(self.objects):
            distance = math.dist((fused.x, fused.y, fused.z), (detection.x, detection.y, detection.z))
            if fused.label == detection.label and distance < best_distance:
                best, best_distance = index, distance
        return best
