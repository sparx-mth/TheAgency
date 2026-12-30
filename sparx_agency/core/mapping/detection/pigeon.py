"""PIGEON's detector pair as one detector: routing, the ``staircases`` co-query, score gates and order (ROS-free).

What ``pigeon/planner/random_fusion_planner.py`` of ``pechpo/pigeon`` at
``4640ab7`` (MIT) hands its segmenter for one frame (``_run_detector`` lines
211-331, ``_prepare_update`` lines 333-403), behind the shared
:class:`~sparx_agency.core.mapping.interfaces.detection_model.DetectionModel`:

1. **Class name and routing** (``pigeon_classes``). Each requested class is
   asked for under upstream's name; a COCO name goes to YOLOv7, anything else
   to OWLv2, all of OWLv2's classes in one multi-query pass.
2. **Co-query.** While ``multi_floor`` is on, upstream's query list is the
   target plus the literal class ``staircases``, which is OWLv2's. A box
   takes its best query's label, so that second query takes boxes away from
   an OWLv2 target; it is therefore added here whenever OWLv2 is asked for
   anything. Its own boxes are returned only to a client that asked for
   ``staircases``. When every requested class is YOLOv7's the extra pass
   could change nothing that is returned, and is not run.
3. **Order.** YOLOv7's boxes, then OWLv2's ``staircases`` boxes, then
   OWLv2's other boxes, stably sorted by the top edge (as a fraction of the
   frame), ascending.
4. **Planner gate.** A box scoring below ``target_gate`` (``staircases``:
   ``stairs_gate``) is dropped; upstream applies 0.30 / 0.15 on MP3D and no
   gate on HM3D (``None`` here).
5. **Pixels.** ``round(fraction * size)`` clamped into the frame; an empty
   box is dropped (``normalized_detection.pixel_box``).

Only stair boxes undergo upstream's centre/half-size merge (lines 266-303).
It operates on frame fractions, before any rounding or planner score gate.

The detectors' own thresholds (YOLOv7 NMS 0.25, OWLv2 0.20) are theirs
(``Yolov7Config``, ``Owlv2Config``). Model packages are imported lazily by
the two detectors; this module needs only the standard library and numpy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from sparx_agency.core.common.math.bbox import xyxy_to_cxcywh
from sparx_agency.core.common.types.perception import Detection2D
from sparx_agency.core.mapping.detection.normalized_detection import NormalizedDetection, normalized, pixel_box
from sparx_agency.core.mapping.detection.owlv2 import Owlv2Config, Owlv2Detector
from sparx_agency.core.mapping.detection.pigeon_classes import STAIRCASES, detector_class, routes_to_yolov7
from sparx_agency.core.mapping.detection.yolov7 import Yolov7Config, Yolov7Detector
from sparx_agency.core.mapping.interfaces.detection_model import DetectionModel


def _merge_stairs(boxes):
    """Merge in patch order, rescanning after the enclosing rectangle grows."""
    boxes = list(boxes)
    for i, first in enumerate(boxes):
        bounds, score, removed = first.xyxy, first.score, 0
        while True:
            before = len(boxes)
            for j in range(len(boxes) - 1, i, -1):
                other = boxes[j]
                x, y, w, h = xyxy_to_cxcywh(bounds)
                ox, oy, ow, oh = xyxy_to_cxcywh(other.xyxy)
                if abs(x - ox) < (w + ow) / 4 and abs(y - oy) < (h + oh) / 4:
                    a, b, c, d = other.xyxy
                    bounds = (min(a, bounds[0]), min(b, bounds[1]), max(c, bounds[2]), max(d, bounds[3]))
                    score += other.score
                    removed += 1
                    boxes.pop(j)
            if before == len(boxes):
                break
        if removed:
            # The release divides by the number absorbed, not the group size.
            # Saturate only for our [0,1] wire contract; all score gates are <=1.
            boxes[i] = normalized(STAIRCASES, min(1.0, score / removed), bounds)
    return boxes


@dataclass(frozen=True)
class PigeonDetectorConfig:
    """Configuration of :class:`PigeonDetector`; the defaults are PIGEON's on MP3D.

    Attributes:
        yolov7: The COCO branch (NMS confidence 0.25, IoU 0.45).
        owlv2: The open-vocabulary branch (threshold 0.20).
        multi_floor: Upstream's multi-floor stair processing is on (MP3D,
            HM3D v1): ``staircases`` joins every OWLv2 query.
        target_gate: Least score of a returned box (upstream: 0.30 on MP3D,
            ``None`` on HM3D).
        stairs_gate: The same for ``staircases`` boxes (upstream: 0.15 on
            MP3D, ``None`` on HM3D).
    """

    yolov7: Yolov7Config = field(default_factory=Yolov7Config)
    owlv2: Owlv2Config = field(default_factory=Owlv2Config)
    multi_floor: bool = True
    target_gate: Optional[float] = 0.30
    stairs_gate: Optional[float] = 0.15

    def __post_init__(self) -> None:
        if not isinstance(self.yolov7, Yolov7Config) or not isinstance(self.owlv2, Owlv2Config):
            raise ValueError("yolov7 and owlv2 must be Yolov7Config and Owlv2Config")
        if type(self.multi_floor) is not bool:
            raise ValueError("multi_floor must be a bool")
        for name in ("target_gate", "stairs_gate"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not math.isfinite(value) or not 0.0 <= value <= 1.0):
                raise ValueError("%s must be None or in [0, 1], got %r" % (name, value))

    @property
    def device(self) -> str:
        return self.yolov7.device

    @property
    def conf_thresh(self) -> float:
        """The lowest score either detector emits at, for the service's provenance record."""
        return min(self.yolov7.conf_thresh, self.owlv2.conf_thresh)


class PigeonDetector(DetectionModel):
    """YOLOv7 for COCO classes, OWLv2 for the rest, composed as PIGEON composes them.

    A returned detection carries the caller's own word for its class (the
    prompt), whatever name the detector was asked under.
    """

    def __init__(self, config: Optional[PigeonDetectorConfig] = None, *, yolov7_detector=None,
                 owlv2_detector=None) -> None:
        self.cfg = config or PigeonDetectorConfig()
        self._yolov7 = yolov7_detector if yolov7_detector is not None else Yolov7Detector(self.cfg.yolov7)
        self._owlv2 = owlv2_detector if owlv2_detector is not None else Owlv2Detector(self.cfg.owlv2)
        self._prompts: List[str] = []
        self._yolov7_classes: List[str] = []
        self._owlv2_queries: List[str] = []
        self._prompt_of: Dict[str, str] = {}             # the label a detector emits -> the caller's prompt
        self._last_diagnostics: Dict[str, object] = {}

    @property
    def prompts(self) -> List[str]:
        return list(self._prompts)

    @property
    def yolov7_classes(self) -> List[str]:
        return list(self._yolov7_classes)

    @property
    def owlv2_queries(self) -> List[str]:
        return list(self._owlv2_queries)

    @property
    def yolov7_detector(self):
        return self._yolov7

    @property
    def owlv2_detector(self):
        return self._owlv2

    def set_prompts(self, prompts: Sequence[str]) -> None:
        cleaned = [str(p).strip() for p in prompts if str(p).strip()]
        if not cleaned:
            raise ValueError("set_prompts requires at least one non-empty prompt")
        yolov7_classes: List[str] = []
        owlv2_queries: List[str] = []
        prompt_of: Dict[str, str] = {}
        for prompt in cleaned:
            name = detector_class(prompt)
            to_yolov7 = routes_to_yolov7(name)
            emitted = name.strip().lower() if to_yolov7 else name      # YOLOv7 answers in COCO's lower-case names
            if emitted in prompt_of:
                continue                                 # two prompts for one class: the first one names it
            prompt_of[emitted] = prompt
            (yolov7_classes if to_yolov7 else owlv2_queries).append(name)
        if self.cfg.multi_floor and owlv2_queries and STAIRCASES not in owlv2_queries:
            owlv2_queries.append(STAIRCASES)             # upstream's co-query; its boxes are not returned
        if yolov7_classes:
            self._yolov7.set_prompts(yolov7_classes)
        if owlv2_queries:
            self._owlv2.set_prompts(owlv2_queries)
        self._prompts, self._prompt_of = cleaned, prompt_of
        self._yolov7_classes, self._owlv2_queries = yolov7_classes, owlv2_queries

    def warmup(self) -> None:
        """Load both models, so that a missing checkpoint fails at start-up and not on the first OWLv2 target."""
        for detector in (self._yolov7, self._owlv2):
            if hasattr(detector, "warmup"):
                detector.warmup()

    def detect(self, rgb: np.ndarray) -> List[Detection2D]:
        if not self._prompts:
            raise RuntimeError("set_prompts() must be called before detect()")
        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected HxWx3 RGB array, got shape %s" % (image.shape,))
        height, width = int(image.shape[0]), int(image.shape[1])
        closed: List[NormalizedDetection] = list(self._yolov7.predict(image)) if self._yolov7_classes else []
        opened: List[NormalizedDetection] = list(self._owlv2.predict(image)) if self._owlv2_queries else []
        combined = (closed + _merge_stairs(d for d in opened if d.label == STAIRCASES)
                    + [d for d in opened if d.label != STAIRCASES])
        combined.sort(key=lambda detection: detection.xyxy[1])       # stable: upstream's order within a row
        counts = {"unrequested": 0, "below_gate": 0, "empty_box": 0}
        detections: List[Detection2D] = []
        for detection in combined:
            prompt = self._prompt_of.get(detection.label)
            if prompt is None:
                counts["unrequested"] += 1               # the co-query's boxes, or a COCO name that only contains a prompt
                continue
            gate = self.cfg.stairs_gate if detection.label == STAIRCASES else self.cfg.target_gate
            if gate is not None and float(detection.score) < float(gate):
                counts["below_gate"] += 1
                continue
            box = pixel_box(detection.xyxy, width, height)
            if box is None:
                counts["empty_box"] += 1
                continue
            detections.append(Detection2D(label=prompt, score=float(detection.score), bbox_xyxy=box,
                                          frame_w=width, frame_h=height))
        self._last_diagnostics = dict(counts, mode="pigeon", yolov7_classes=list(self._yolov7_classes),
                                      owlv2_queries=list(self._owlv2_queries), yolov7_boxes=len(closed),
                                      owlv2_boxes=len(opened), returned=len(detections))
        return detections

    def recheck(self, rgb: np.ndarray, prompt: str, threshold: float) -> List[NormalizedDetection]:
        """OWLv2 alone, asked for one class: what upstream's pre-STOP check runs on a stored frame.

        ``planner/vlm_fusion_bev_planner.py`` line 187 calls
        ``owl_v2(image, threshold=0.15, filter_class=[target])``: the target
        is the only query (no ``staircases`` co-query), OWLv2 answers
        whichever detector the class is routed to frame by frame, and every
        box above the threshold comes back with no planner gate. The
        prompts set for :meth:`detect` are left as they are.

        Args:
            rgb: ``HxWx3`` uint8 RGB frame.
            prompt: The caller's word for the class; asked for under upstream's name.
            threshold: Score a box must exceed.

        Returns:
            The boxes as fractions of the frame, labelled ``prompt``, in the model's patch order.
        """
        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected HxWx3 RGB array, got shape %s" % (image.shape,))
        word = str(prompt).strip()
        if not word:
            raise ValueError("recheck requires a non-empty class")
        found = self._owlv2.predict(image, queries=[detector_class(word)], threshold=float(threshold))
        return [normalized(word, detection.score, detection.xyxy) for detection in found]

    def diagnostics(self) -> Dict[str, object]:
        return dict(self._last_diagnostics)

    def preprocessing(self) -> Dict[str, object]:
        info: Dict[str, object] = {
            "routing": "upstream class name; COCO name -> YOLOv7, anything else -> OWLv2 (one multi-query pass)",
            "co_query": STAIRCASES if self.cfg.multi_floor else None,
            "order": "YOLOv7, OWLv2 staircases, OWLv2 others; stable sort by top edge",
            "planner_gate": {"target": self.cfg.target_gate, STAIRCASES: self.cfg.stairs_gate},
            "boxes": "round(fraction * size) clamped to [0, size - 1]; empty boxes dropped",
            "yolov7_classes": list(self._yolov7_classes), "owlv2_queries": list(self._owlv2_queries),
        }
        for name, detector in (("yolov7", self._yolov7), ("owlv2", self._owlv2)):
            if hasattr(detector, "preprocessing"):
                info[name] = detector.preprocessing()
        return info
