"""Simulator boxes and masks behind the three clients the released ASCENT actor calls for perception.

``map_controller.py:693-798`` reaches perception through exactly three objects:
``_coco_object_detector`` (D-FINE), ``_object_detector`` (GroundingDINO) and
``_mobile_sam``. Replacing those, and nothing else, puts ideal perception in
front of ASCENT's own routing, score gates, erosion, DBSCAN, object memory,
BLIP-2 verification, PointNav, rejection and STOP. The answers use the
release's ``ObjectDetections`` and its 0/1 ``uint8`` mask.

What is reported is the :class:`GroundTruthDetector`'s decision (publisher's
goal instances, pixel floor, on-object filter), so a run here sees the same
ground truth as a ``legacy``-closing one. Only the names change, to ASCENT's:
each target instance is reported once, by the detector ASCENT would accept it
from (COCO names from the closed one, the rest from the open one).
"""
from __future__ import annotations

from collections import Counter
from importlib import import_module

import numpy as np

from sparx_agency.core.mapping.detection.ascent_vocabulary import COCO, GOALS
from sparx_agency.core.planning.object_search.perception.target_prompts import STAIR_LABELS
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError
from sparx_agency.tasks.planning.objnav_benchmark_runtime.ground_truth.mp3d_categories import GOAL_LABELS

STAIR = 'stair'


def native_name(category):
    """``(phrase, closed)``: one name ASCENT accepts for the category, and whether it reads it from D-FINE."""
    names = GOALS[category].split('|')
    for name in names:
        if name in COCO:
            return name, True
    return names[0], False


class GroundTruthClients:
    """The oracle's answer to one frame, split over ASCENT's detector and mask clients.

    Args:
        detector: The oracle detector the factory built on the environment's source.
        segmenter: Its exact-mask counterpart.
        detections_type: ``vlfm.vlm.detections.ObjectDetections``; imported from the release by default.
    """

    def __init__(self, detector, segmenter, detections_type=None):
        self.detector, self.segmenter = detector, segmenter
        self._type = detections_type
        self.phrases = {}
        self.counts = Counter()
        self.closed, self.open = _Detector(self, True), _Detector(self, False)
        self.masks = _Masks(self)

    def begin_episode(self, category):
        label = GOAL_LABELS[category]
        self.phrases = {label: native_name(category), **{stair: (STAIR, False) for stair in STAIR_LABELS}}
        self.detector.set_episode_prompts(tuple(self.phrases))
        self.counts.clear()

    def install(self, controller):
        """Replace the perception clients of one ``MapController``; every other client stays the release's."""
        for attr, client in (('_coco_object_detector', self.closed), ('_object_detector', self.open),
                             ('_mobile_sam', self.masks)):
            if not hasattr(controller, attr):
                raise ObjNavInternalError('ASCENT has no %s to replace' % attr)
            setattr(controller, attr, client)

    def detections(self, image, closed):
        # The strict lookup ends the run unless this is the frame the simulator published.
        if self.detector.source.lookup(image) is not self.detector._last_ids:
            self.detector.detect(image)
            self.counts['frames'] += 1
            for key in ('off_object', 'trimmed_to_object', 'unjudged'):
                self.counts[key] += self.detector.last_diagnostics[key]
        chosen = [(self.phrases[d.cls][0], d) for d in self.detector.last_detections
                  if self.phrases[d.cls][1] is closed]
        height, width = image.shape[:2]
        size = np.array([width, height, width, height], dtype=np.float64)
        if self._type is None:
            self._type = import_module('vlfm.vlm.detections').ObjectDetections
        for phrase, _ in chosen:
            self.counts['stair_boxes' if phrase == STAIR else 'target_boxes'] += 1
        return self._type.from_json(dict(boxes=[(np.asarray(d.xyxy) / size).tolist() for _, d in chosen],
                                         logits=[float(d.conf) for _, d in chosen],
                                         phrases=[phrase for phrase, _ in chosen]), image_source=image)

    def mask(self, image, bbox):
        # ASCENT hands back normalised float32 boxes in pixels; the oracle's are whole pixels.
        box = tuple(float(round(v)) for v in bbox)
        if box not in self.detector.last_instances_by_box or not np.allclose(box, bbox, atol=1e-2, rtol=0):
            raise ObjNavInternalError('ASCENT asked for a mask of a box the ground truth did not report: %r' % (bbox,))
        mask = self.segmenter.segment(image, [box])[0].astype(np.uint8)
        self.counts['masks'] += 1
        self.counts['mask_pixels'] += int(mask.sum())
        return mask

    def describe(self):
        return dict(replaced={'_coco_object_detector': 'D-FINE-X', '_object_detector': 'GroundingDINO',
                              '_mobile_sam': 'MobileSAM'},
                    kept=['BLIP-2 ITC', 'RAM++', 'RedNet', 'Places365', 'PointNav', 'ObjectPointCloudMap'],
                    score=1.0, target_names={c: native_name(c)[0] for c in GOALS})


class _Detector:
    """``predict`` with both release signatures: D-FINE's has no caption, GroundingDINO's does."""

    def __init__(self, clients, closed):
        self.clients, self.is_closed = clients, closed

    def predict(self, image_numpy, caption=''):
        return self.clients.detections(image_numpy, self.is_closed)


class _Masks:
    def __init__(self, clients):
        self.clients = clients

    def segment_bbox(self, image, bbox):
        return self.clients.mask(image, bbox)
