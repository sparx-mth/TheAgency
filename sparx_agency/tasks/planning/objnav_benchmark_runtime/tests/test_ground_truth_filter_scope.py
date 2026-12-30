"""The on-object filter is the ground-truth oracle's alone: real perception never meets the annotations' boxes.

``GroundTruthDetector._on_object`` judges the semantic sensor's pixels against the annotations' 3-D boxes,
and ``GroundTruthSegmenter`` reuses the pixels it judged. Real perception -- YOLO-World or Grounding DINO
boxes, Segment Anything masks, the strict standard inputs -- must never be clipped by those boxes. What keeps
the two apart, layer by layer:

* the policy factory builds the oracle pair only for ``--perception ground-truth``. A service run gets the
  service clients, no oracle class and no oracle key in its record, and its detections and masks reach the
  perception cycle as the services returned them (here);
* the factory refuses the oracle's knobs or a ground-truth source in a service run, and a segmentation service
  in a ground-truth run (``test_ground_truth_perception.test_the_factory_refuses_contradictions``);
* the oracle segmenter refuses any detector but the oracle's (here);
* the launcher refuses ``PERCEPTION=ground-truth`` with ``SEGMENTATION=1`` before planning or starting
  anything (here);
* ``--standard-inputs`` refuses ground-truth perception before any service or scene
  (``test_mp3d_standard_inputs.test_incompatible_strict_inputs_fail_before_services_or_scene_load``).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from sparx_agency.core.planning.object_search.interfaces import Detection
from sparx_agency.core.planning.objnav.labels.datasets.hm3d import hm3d_label_mapper
from sparx_agency.core.planning.objnav.types.episode import ObjNavEpisode
from sparx_agency.core.planning.objnav.types.observation import ObjNavObservation
from sparx_agency.core.planning.objnav.types.pose import AgentPose
from sparx_agency.tasks.planning.objnav_benchmark_runtime.detector_options import PERCEPTION_SERVICE, STANDARD_DETECTOR
from sparx_agency.tasks.planning.objnav_benchmark_runtime.ground_truth.perception import (
    GroundTruthDetector, GroundTruthSegmenter)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.entrypoint import method_defaults
from sparx_agency.tasks.planning.objnav_benchmark_runtime.hm3d.protocol import HM3D_V1
from sparx_agency.tasks.planning.objnav_benchmark_runtime.policy_factory import build_policy
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_ground_truth_perception import arguments
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_method import FakeLLM

MAPPER = hm3d_label_mapper()
SERVICES = Path(__file__).resolve().parents[1] / "benchmark_services.sh"
#: What the oracle detector adds to a frame's detector evidence; a service run's evidence carries none of it.
ORACLE_EVIDENCE = {"off_object", "trimmed_to_object", "unjudged"}
#: The one chair the service reports: seen through a doorway, 4 m out beside a wall 2 m ahead (``wall_frame``).
CHAIR_BOX = (480.0, 150.0, 560.0, 250.0)

#: ``(agent, detector backend, --standard-inputs, Segment Anything)``: every service perception the agents run.
SERVICE_RUNS = [
    ("rpt", "yolo_world", False, False),
    ("rpt", "yolo_world", False, True),
    ("rpt", STANDARD_DETECTOR, True, False),
    ("rpt", STANDARD_DETECTOR, True, True),
    ("rpt_room_llm", "yolo_world", False, False),
    ("rpt_room_llm", "yolo_world", False, True),
    ("falcon-yolo", "yolo_world", False, True),
]


class ServiceDetector:
    """Stands in for ``HttpDetector`` (YOLO-World or Grounding DINO): one confident chair, whatever the frame."""

    def __init__(self, url, vocabulary, timeout_s=30.0, expected_backend=None, *, episode_scoped=False):
        self.backend, self.timeout_s, self.episode_scoped = expected_backend, timeout_s, episode_scoped

    def health(self):
        return {"model": "service", "device": "cpu", "classes": list(MAPPER.vocabulary()),
                "metadata": {"backend": self.backend, "checkpoint_sha256": "x",
                             "detector_config": {"conf_thresh": 0.0}}}

    def set_episode_prompts(self, prompts):
        self.prompts = tuple(prompts)

    def detect(self, rgb):
        return [Detection("chair", 0.9, CHAIR_BOX)]


class ServiceSegmenter:
    """Stands in for ``HttpSegmenter`` (Segment Anything): each prompted box, whole, as its mask."""

    def __init__(self, url, timeout_s=30.0, expected_model=None):
        self.timeout_s = timeout_s
        self.last_masks = ()

    def health(self):
        return {"model": "sam", "device": "cpu", "metadata": {"backend": "segment_anything"}}

    def segment(self, rgb, boxes):
        masks = []
        for x1, y1, x2, y2 in boxes:
            mask = np.zeros(np.asarray(rgb).shape[:2], dtype=bool)
            mask[int(y1):int(y2), int(x1):int(x2)] = True
            masks.append(mask)
        self.last_masks = tuple(masks)
        return masks


class VerifiedModel(FakeLLM):
    """Stands in for the verified VLM or room-LLM client: an identity, never asked anything here."""

    def __init__(self, client):
        super().__init__()

    def health(self):
        return {"model": "model", "digest": "sha256:0"}


def wall_frame(camera):
    """A wall 2 m ahead with the chair's window 4 m out: depth that would put it far off any box on the wall."""
    k = camera.intrinsics
    rgb = np.zeros((k.height, k.width, 3), np.uint8)
    depth = np.full((k.height, k.width), 2.0, np.float32)
    x1, y1, x2, y2 = (int(v) for v in CHAIR_BOX)
    depth[y1:y2, x1:x2] = 4.0
    return rgb, depth


@pytest.mark.parametrize("agent,backend,standard_inputs,sam", SERVICE_RUNS)
def test_a_service_run_builds_no_oracle_and_hands_its_detections_and_masks_to_the_method_unclipped(
        agent, backend, standard_inputs, sam, monkeypatch):
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.services import http_detector, http_segmenter, llm
    monkeypatch.setattr(http_detector, "HttpDetector", ServiceDetector)
    monkeypatch.setattr(http_segmenter, "HttpSegmenter", ServiceSegmenter)
    monkeypatch.setattr(llm, "VerifiedLLMClient", VerifiedModel)
    monkeypatch.setattr(llm, "VerifiedRoomClient", VerifiedModel)
    args = arguments(agent=agent, perception=PERCEPTION_SERVICE, detector_backend=backend,
                     standard_inputs=standard_inputs, segmentation=True if sam else None,
                     segmenter_url="http://127.0.0.1:2" if sam else None)
    policy, method = build_policy(args, MAPPER, defaults=method_defaults(HM3D_V1))
    # Built: the services' clients and nothing of the oracle's, in the policy or in its frozen record.
    assert isinstance(policy.detector, ServiceDetector) and not isinstance(policy.detector, GroundTruthDetector)
    assert isinstance(policy.segmenter, ServiceSegmenter) if sam else policy.segmenter is None
    assert "ground_truth" not in method and "perception" not in method and method.get("publishable") is not False
    assert method["ground_truth_semantics"] is False and "on_object_m" not in json.dumps(method)
    # Run: the chair beyond the wall's depth is kept as the service boxed it, its mask as the service drew it.
    camera = HM3D_V1.camera()
    policy.reset(ObjNavEpisode("scene/000000", "scene", HM3D_V1.benchmark, "val", "chair", camera,
                               HM3D_V1.actions(), HM3D_V1.max_steps), MAPPER.target_labels("chair"))
    rgb, depth = wall_frame(camera)
    policy.perception.observe(ObjNavObservation(rgb, depth, AgentPose(0.0, 0.0, 0.0, 0.0), camera, "chair", 0))
    cycle = policy.perception
    assert [(d.cls, d.xyxy) for d in cycle.detections] == [("chair", CHAIR_BOX)]
    assert not ORACLE_EVIDENCE & set(cycle.detector_evidence)
    if sam:
        (detection, mask), = cycle.masks.items()
        assert detection.xyxy == CHAIR_BOX and mask is policy.segmenter.last_masks[0]
        assert int(mask.sum()) == 80 * 100, "the whole box: nothing trimmed"
    else:
        assert cycle.masks is None


def test_the_oracle_segmenter_refuses_any_detector_but_the_oracles():
    """Ground-truth masks -- the filter's on-box pixels among them -- exist only for the oracle detector's instances."""
    for detector in (ServiceDetector("http://127.0.0.1:1", MAPPER.vocabulary(), expected_backend="yolo_world"),
                     ServiceDetector("http://127.0.0.1:1", MAPPER.vocabulary(), expected_backend=STANDARD_DETECTOR),
                     object()):
        with pytest.raises(TypeError, match="cannot follow"):
            GroundTruthSegmenter(detector)


@pytest.mark.skipif(shutil.which("bash") is None, reason="the launcher is a bash script")
def test_the_launcher_refuses_ground_truth_perception_with_the_segmentation_service(tmp_path):
    """``PERCEPTION=ground-truth`` with ``SEGMENTATION=1`` would put Segment Anything behind the oracle's boxes;
    ``objnav_services_up`` dies on it before it plans the GPU or starts a service. Run as the launchers run it
    (``set -euo pipefail``), with every tool that could start or probe a service shadowed and both interpreters
    ``false``, so even a launcher that lost the refusal could not start anything from a test."""
    script = ('set -euo pipefail; die() { printf "%s\\n" "$*" >&2; exit 1; }; say() { :; }; '
              'for tool in ollama docker nvidia-smi curl; do eval "$tool() { exit 97; }"; done; '
              'source "$1" && objnav_services_defaults && objnav_services_up')
    env = {"HOME": str(tmp_path), "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "AGENT": "rpt",
           "PERCEPTION": "ground-truth", "SEGMENTATION": "1", "RUN_MODULE": "unused", "RECORD": "0",
           "REPO": str(tmp_path), "HAB_PY": "/bin/false", "DETECT_PY": "/bin/false",
           "SERVICE_DIR": str(tmp_path), "LOG": str(tmp_path / "services.log")}
    out = subprocess.run(["bash", "-c", script, "_", str(SERVICES)], env=env, capture_output=True, text=True,
                         timeout=60)
    assert out.returncode == 1 and "SEGMENTATION=1 contradicts it" in out.stderr
    assert not (tmp_path / "services.log").exists(), "refused before anything was planned or logged"




