"""The ``pigeon`` backend's re-detection for the pre-STOP check: detector, service route and client (zero torch).

PIGEON's final check runs OWLv2 alone on a stored frame for the one target
class at 0.15 (``pigeon/planner/vlm_fusion_bev_planner.py`` line 187). Here:
``PigeonDetector.recheck`` with a canned OWLv2 branch, the service's
``/detect/recheck`` over a real socket, and ``HttpDetector.recheck``. Also
this repository's stair prompts reaching the detector as upstream's one
``staircases`` class.
"""
from __future__ import annotations

import threading
from typing import List, Optional, Sequence

import numpy as np
import pytest

from sparx_agency.core.mapping.detection.normalized_detection import NormalizedDetection
from sparx_agency.core.mapping.detection.pigeon import PigeonDetector, PigeonDetectorConfig
from sparx_agency.core.mapping.detection.pigeon_classes import STAIRCASES, detector_class
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError
from sparx_agency.tasks.mapping.scene_graph.serve.detection_server import _make_server, _ServerContext
from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.http_detector import HttpDetector

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
VOCABULARY = ["sofa", "couch", "staircase", "stairs"]
METADATA = {"backend": "pigeon", "checkpoint_sha256": "fixture", "detector_config": {"conf_thresh": 0.2}}


class _Owl:
    """An OWLv2 branch with canned boxes: it answers the queries of the call, above the call's threshold."""

    def __init__(self, boxes: Sequence[NormalizedDetection]) -> None:
        self.boxes, self.prompts, self.calls = list(boxes), [], []

    def set_prompts(self, prompts: Sequence[str]) -> None:
        self.prompts.append(list(prompts))

    def predict(self, rgb, queries: Optional[Sequence[str]] = None, threshold: Optional[float] = None):
        self.calls.append((None if queries is None else list(queries), threshold))
        asked = self.prompts[-1] if queries is None else list(queries)
        return [box for box in self.boxes if box.label in asked and box.score > (0.2 if threshold is None else threshold)]


class _Yolo:
    def __init__(self) -> None:
        self.prompts: List[List[str]] = []

    def set_prompts(self, prompts: Sequence[str]) -> None:
        self.prompts.append(list(prompts))

    def predict(self, rgb):
        return []


def router():
    owl = _Owl([NormalizedDetection("couch", 0.17, (0.25, 0.25, 0.75, 0.75)),
                NormalizedDetection("couch", 0.12, (0.0, 0.0, 0.2, 0.2)),
                NormalizedDetection(STAIRCASES, 0.5, (0.1, 0.6, 0.4, 0.9))])
    detector = PigeonDetector(PigeonDetectorConfig(), yolov7_detector=_Yolo(), owlv2_detector=owl)
    detector.set_prompts(VOCABULARY)
    return detector, owl


def test_this_repositorys_stair_prompts_are_upstreams_one_stair_class():
    assert detector_class("stairs") == detector_class("staircase") == STAIRCASES
    detector, owl = router()
    assert detector.yolov7_classes == ["couch"] and detector.owlv2_queries == [STAIRCASES], "upstream's query list"
    boxes = detector.detect(FRAME)
    assert [(box.label, box.score) for box in boxes] == [("staircase", 0.5)], "the caller's first word for stairs"


def test_recheck_asks_owlv2_alone_for_upstreams_class_at_the_callers_threshold():
    detector, owl = router()
    found = detector.recheck(FRAME, "sofa", 0.15)
    assert owl.calls[-1] == (["couch"], 0.15), "the target alone, under upstream's name; no staircases co-query"
    assert [(box.label, box.score, box.xyxy) for box in found] == [("sofa", 0.17, (0.25, 0.25, 0.75, 0.75))]
    assert detector.owlv2_queries == [STAIRCASES] and len(owl.prompts) == 1, "the prompts in force are left alone"
    assert detector.recheck(FRAME, "sofa", 0.1)[1].score == 0.12, "no planner gate: every box above the threshold"
    with pytest.raises(ValueError, match="non-empty class"):
        detector.recheck(FRAME, " ", 0.15)
    with pytest.raises(ValueError, match="HxWx3"):
        detector.recheck(FRAME[..., 0], "sofa", 0.15)


def test_the_service_rechecks_one_class_and_the_client_reads_unrounded_pixels():
    detector, owl = router()
    server = _make_server(_ServerContext(detector, "fixture", "cpu", VOCABULARY, METADATA), "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = HttpDetector("http://127.0.0.1:%d" % server.server_port, VOCABULARY, expected_backend="pigeon",
                          episode_scoped=True)
    try:
        assert not client.recheck_available
        client.health()
        assert client.recheck_available, "the service says it can"
        client.set_episode_prompts(("couch", "staircase", "stairs"))
        before = client.detect(FRAME)
        found = client.recheck(FRAME, "sofa", 0.15)
        assert [(d.cls, d.conf, d.xyxy) for d in found] == [("sofa", 0.17, (160.0, 120.0, 480.0, 360.0))]
        assert owl.calls[-1] == (["couch"], 0.15)
        assert client.last_detections == tuple(before), "the frame in hand keeps its own record"
        assert [d.cls for d in client.detect(FRAME)] == ["staircase"], "the episode's prompts still stand"
        with pytest.raises(ObjNavInternalError, match="vocabulary"):
            client.recheck(FRAME, "table", 0.15)
        with pytest.raises(ObjNavInternalError, match="Detector service failed"):
            client.recheck(FRAME, "sofa", 1.5)             # the service refuses a threshold outside [0, 1]
    finally:
        server.shutdown()
        server.server_close()
