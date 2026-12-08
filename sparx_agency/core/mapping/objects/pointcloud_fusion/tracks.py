"""A fused object and the evidence kept for each label it was seen as.

The records of PIGEON's ``fusion_pointcloud_map.py`` (``LabelTrack`` and
``FusedObject``), with the cloud held as voxel keys (``voxels.py``) instead
of a CuPy array. The field names follow the upstream ones so the two can be
read side by side.

numpy only; Python 3.8 syntax.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

from sparx_agency.core.mapping.objects.pointcloud_fusion.voxels import EMPTY, merged, voxel_points


@dataclass
class LabelTrack:
    """What has been fused for one label of one object.

    Attributes:
        volume: Points fused so far -- the size of every detection's cluster
            before voxelisation, plus the voxels of every frame the object
            stood in view of without a detection. It weights the confidence.
        confidence: The volume-weighted mean of the detections' confidences
            (a frame in view without a detection counts as 0), scaled by
            every verifier answer since.
        keys: The fused cloud, as sorted unique voxel keys.
    """

    volume: int = 0
    confidence: float = 0.0
    keys: np.ndarray = field(default_factory=lambda: EMPTY)

    @property
    def is_empty(self) -> bool:
        return len(self.keys) == 0


@dataclass
class FusedObject:
    """One object hypothesis, fused over the frames that saw it.

    Attributes:
        labels: The evidence per label.
        id: Its number in the memory, from 1.
        best_label: The label with the most ``volume * confidence``.
        floor_id: The storey it was first seen from (the caller's own id).
        confirmed: Whether the verifier's LAST answer about it was yes.
        in_sight: Whether this frame's detections or scene cloud overlap it.
        blacklisted: Never a target again (the verifier placed it outdoors).
        confirmation_count: Verifier answers applied to it.
        true_confirmation_count: ... of which yes.
        directional_confirmation_count: Confirmations made from a viewpoint walked to.
        last_confirm_step: The memory step of the last answer; -3 before any.
        need_more_view_pos: Fewer viewpoints than wanted were found: draw them again.
        last_submitted_view_pos: The viewpoint the agent was last sent to, or None.
        view_positions: ``(K, 2)`` candidate standing points around it.
        view_pos_valid: ``(K,)`` whether each may still be visited.
        visited_view_pos_count: Viewpoints visited.
        dense_view_sampling_attempted: Its viewpoints ran out and were drawn
            again on the dense ray set; they are drawn on it from then on.
        center: The mean of the target label's cloud, ``(3,)``, or None.
        image_ids: The frame to show the verifier for each viewpoint.
    """

    labels: Dict[str, LabelTrack]
    id: int
    best_label: str
    floor_id: Any = None
    confirmed: bool = False
    in_sight: bool = True
    blacklisted: bool = False
    confirmation_count: int = 0
    true_confirmation_count: int = 0
    directional_confirmation_count: int = 0
    last_confirm_step: int = -3
    need_more_view_pos: bool = False
    last_submitted_view_pos: Optional[int] = None
    view_positions: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float64))
    view_pos_valid: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    visited_view_pos_count: int = 0
    dense_view_sampling_attempted: bool = False
    center: Optional[np.ndarray] = None
    image_ids: Optional[List[Optional[int]]] = None

    def track(self, label: str) -> LabelTrack:
        """The evidence for ``label``, created empty when there is none yet."""
        if label not in self.labels:
            self.labels[label] = LabelTrack()
        return self.labels[label]

    def tracks(self) -> Iterator[LabelTrack]:
        """Every label's evidence that holds a cloud."""
        return (track for track in self.labels.values() if not track.is_empty)

    def keys(self) -> np.ndarray:
        """The object's whole cloud: the union of its labels' voxels."""
        out = EMPTY
        for track in self.tracks():
            out = merged(out, track.keys)
        return out


def merge_track(source: LabelTrack, destination: LabelTrack) -> None:
    """Fold ``source`` into ``destination``: confidences averaged by volume, clouds united.

    A ``source`` without a cloud and with confidence 0 is a frame that had
    the object in view and did not detect it: it pulls the confidence down
    by its volume and leaves the cloud alone.
    """
    volume = int(destination.volume) + int(source.volume)
    if volume <= 0:
        return
    destination.confidence = (destination.volume * destination.confidence + source.volume * source.confidence) / volume
    destination.volume = volume
    destination.keys = merged(source.keys, destination.keys)


def best_label(obj: FusedObject) -> str:
    """The label with the largest ``volume * confidence``; empty when none is positive."""
    name, score = "", 0.0
    for label, track in obj.labels.items():
        if not track.is_empty and track.volume * track.confidence > score:
            name, score = label, track.volume * track.confidence
    return name


def track_center(track: LabelTrack, size_m: float) -> Optional[np.ndarray]:
    """The mean of a label's cloud, ``(3,)`` metres, or None for an empty one."""
    if track.is_empty:
        return None
    return voxel_points(track.keys, size_m).mean(axis=0)
