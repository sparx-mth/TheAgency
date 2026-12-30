"""A detection in image fractions, and PIGEON's rule for turning its box into pixels.

PIGEON's detectors report boxes as fractions of the frame; its planner
orders the detections by those fractions and only then rounds each box to
pixels for the segmenter (``pigeon/planner/random_fusion_planner.py`` lines
327 and 394-403). :class:`~sparx_agency.core.common.types.perception.Detection2D`
holds integer pixels only, so the backends that replicate PIGEON keep this
record until the order is settled and convert with :func:`pixel_box`.

Standard library only; Python 3.8 syntax.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from sparx_agency.core.common.types.perception import Detection2D


@dataclass(frozen=True)
class NormalizedDetection:
    """One detection as upstream's detectors report it.

    Attributes:
        label: The class the detector named.
        score: The detector's confidence.
        xyxy: ``(x1, y1, x2, y2)`` as fractions of the frame's width and
            height, origin top-left.
    """

    label: str
    score: float
    xyxy: Tuple[float, float, float, float]


def normalized(label: str, score: float, box: Sequence[float]) -> NormalizedDetection:
    """A :class:`NormalizedDetection` from a detector's label, score and four box fractions."""
    x1, y1, x2, y2 = (float(v) for v in box)
    return NormalizedDetection(str(label), float(score), (x1, y1, x2, y2))


def _clamped(value: float, size: int) -> int:
    return int(max(0, min(size - 1, round(value))))


def pixel_box(xyxy: Sequence[float], width: int, height: int) -> Optional[Tuple[int, int, int, int]]:
    """Upstream's pixel box of a fractional one, or None when it is empty.

    Each coordinate is ``round(fraction * size)`` clamped to ``[0, size - 1]``
    (Python's ``round``: ties to even); a box left without width or height is
    dropped (``random_fusion_planner.py`` lines 394-403).
    """
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    box = (_clamped(x1 * width, width), _clamped(y1 * height, height),
           _clamped(x2 * width, width), _clamped(y2 * height, height))
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return box


def to_detection2d(detection: NormalizedDetection, width: int, height: int) -> Optional[Detection2D]:
    """``detection`` with upstream's pixel box, or None when that box is empty."""
    box = pixel_box(detection.xyxy, width, height)
    if box is None:
        return None
    return Detection2D(label=detection.label, score=float(detection.score), bbox_xyxy=box,
                       frame_w=int(width), frame_h=int(height))
