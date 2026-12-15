"""Unit tests for the PIGEON detector pair: routing, co-query, gates, order, pixel boxes, preset (zero torch)."""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import numpy as np
import pytest

from sparx_agency.core.mapping.detection.normalized_detection import NormalizedDetection, pixel_box
from sparx_agency.core.mapping.detection.owlv2 import Owlv2Config, Owlv2Detector
from sparx_agency.core.mapping.detection.pigeon import PigeonDetector, PigeonDetectorConfig
from sparx_agency.core.mapping.detection.pigeon_classes import (
    COCO_CLASSES, STAIRCASES, detector_class, routes_to_yolov7)
from sparx_agency.core.mapping.detection.registry import default_detection_registry
from sparx_agency.core.mapping.detection.yolov7 import Yolov7Config, Yolov7Detector
from sparx_agency.tasks.mapping.scene_graph.serve.detector_args import parse_args
from sparx_agency.tasks.mapping.scene_graph.serve.pigeon_backend import pigeon_config

#: ``category_to_task_category_id`` of the MP3D ObjectNav v1 validation split.
MP3D_CATEGORIES = ("chair", "table", "picture", "cabinet", "cushion", "sofa", "bed", "chest_of_drawers", "plant",
                   "sink", "toilet", "stool", "towel", "tv_monitor", "shower", "bathtub", "counter", "fireplace",
                   "gym_equipment", "seating", "clothes")
PRESET = (Path(__file__).resolve().parents[4] / "tasks" / "mapping" / "scene_graph" / "serve" / "configs"
          / "pigeon_mp3d.json")
FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


class _Branch:
    """A detector branch that answers with canned boxes of the classes it was asked for."""

    def __init__(self, detections: Sequence[NormalizedDetection], answer_all: bool = False) -> None:
        self.detections, self.answer_all = list(detections), answer_all
        self.prompt_history: List[List[str]] = []
        self.calls = 0

    def set_prompts(self, prompts: Sequence[str]) -> None:
        self.prompt_history.append(list(prompts))

    def predict(self, rgb: np.ndarray) -> List[NormalizedDetection]:
        self.calls += 1
        asked = [p.lower() for p in self.prompt_history[-1]]
        return [d for d in self.detections if self.answer_all or d.label in asked]


def _box(label: str, score: float, top: float = 0.2) -> NormalizedDetection:
    return NormalizedDetection(label, score, (0.1, top, 0.5, top + 0.3))


def _router(yolov7=(), owlv2=(), **config):
    closed, opened = _Branch(yolov7, answer_all=config.pop("answer_all", False)), _Branch(owlv2)
    return PigeonDetector(PigeonDetectorConfig(**config), yolov7_detector=closed, owlv2_detector=opened), closed, opened


def test_mp3d_categories_get_upstreams_names_and_detectors():
    """Spec 4.1 / 4.2: three renamed categories, the rest verbatim; seven to YOLOv7, fourteen to OWLv2."""
    names = [detector_class(category) for category in MP3D_CATEGORIES]
    assert [n for n in names if routes_to_yolov7(n)] == ["chair", "couch", "bed", "potted plant", "sink", "toilet", "tv"]
    assert [n for n in names if not routes_to_yolov7(n)] == [
        "table", "picture", "cabinet", "cushion", "chest_of_drawers", "stool", "towel", "shower", "bathtub",
        "counter", "fireplace", "gym_equipment", "seating", "clothes"]
    # This repository's normalised labels reach the same upstream names, underscores restored.
    assert detector_class("chest of drawers") == "chest_of_drawers" and detector_class("gym equipment") == "gym_equipment"
    assert detector_class("tv monitor") == detector_class("tv_monitor") == detector_class("tv") == "tv"
    assert len(COCO_CLASSES) == 80 and not routes_to_yolov7(STAIRCASES) and not routes_to_yolov7("dining")
    assert routes_to_yolov7(" Couch ") and not routes_to_yolov7("sofa") and not routes_to_yolov7("plant")


def test_pixel_box_is_upstreams_rounding_clamp_and_empty_rule():
    assert pixel_box((0.25469, 0.00208, 1.0, 0.55417), 640, 480) == (163, 1, 639, 266)      # clamped to W - 1
    assert pixel_box((-0.2, 0.0, 0.5, 1.5), 640, 480) == (0, 0, 320, 479)
    assert pixel_box((0.5 / 512, 0.0, 2.5 / 512, 0.5), 512, 480) == (0, 0, 2, 240)          # ties round to even
    assert pixel_box((0.5, 0.2, 0.5004, 0.6), 640, 480) is None and pixel_box((0.1, 0.9995, 0.4, 1.0), 640, 480) is None


def test_one_target_goes_to_one_detector_with_the_staircases_co_query():
    router, closed, opened = _router(yolov7=[_box("chair", 0.8)], owlv2=[_box("cabinet", 0.5), _box(STAIRCASES, 0.9)])
    router.set_prompts(["chair"])
    assert [d.label for d in router.detect(FRAME)] == ["chair"]
    assert closed.prompt_history[-1] == ["chair"] and (closed.calls, opened.calls) == (1, 0)   # OWLv2 could change nothing
    router.set_prompts(["cabinet"])
    detections = router.detect(FRAME)
    assert opened.prompt_history[-1] == ["cabinet", STAIRCASES] and (closed.calls, opened.calls) == (1, 1)
    assert [d.label for d in detections] == ["cabinet"]                                       # the co-query's box is not returned
    assert router.diagnostics()["unrequested"] == 1 and router.diagnostics()["owlv2_queries"] == ["cabinet", STAIRCASES]
    router.set_prompts(["cabinet", STAIRCASES])
    assert opened.prompt_history[-1] == ["cabinet", STAIRCASES]
    assert sorted(d.label for d in router.detect(FRAME)) == ["cabinet", STAIRCASES]
    single, _, opened = _router(owlv2=[_box("cabinet", 0.5)], multi_floor=False)
    single.set_prompts(["cabinet"])
    assert opened.prompt_history[-1] == ["cabinet"]


def test_planner_gates_are_inclusive_and_optional():
    boxes = [_box("cabinet", 0.2999, 0.1), _box("cabinet", 0.30, 0.2), _box(STAIRCASES, 0.1499, 0.3), _box(STAIRCASES, 0.15, 0.65)]
    router, _, _ = _router(owlv2=boxes)
    router.set_prompts(["cabinet", STAIRCASES])
    assert [(d.label, d.score) for d in router.detect(FRAME)] == [("cabinet", 0.30), (STAIRCASES, 0.15)]
    assert router.diagnostics()["below_gate"] == 2
    ungated, _, _ = _router(owlv2=boxes, target_gate=None, stairs_gate=None)                  # upstream on HM3D
    ungated.set_prompts(["cabinet", STAIRCASES])
    assert len(ungated.detect(FRAME)) == 4


def test_stair_merge_uses_frame_fractions_only_for_stairs():
    router, _, _ = _router(owlv2=[_box(STAIRCASES, 0.37, 0.20), _box(STAIRCASES, 0.42, 0.25),
                                 _box("cabinet", 0.8), _box("cabinet", 0.8)])
    router.set_prompts(["cabinet", STAIRCASES])
    merged, *targets = router.detect(FRAME)
    assert merged.label == STAIRCASES and merged.score == pytest.approx(0.79)
    assert merged.bbox_xyxy == (64, 96, 320, 264) and len(targets) == 2
    router, _, _ = _router(owlv2=[_box(STAIRCASES, 0.9), _box(STAIRCASES, 0.8)])
    router.set_prompts([STAIRCASES])
    assert router.detect(FRAME)[0].score == 1.0


def test_checked_in_detector_config_honors_models_root(monkeypatch, tmp_path):
    monkeypatch.setenv("MODELS", str(tmp_path))
    args = parse_args(["--config", str(PRESET)])
    assert all(Path(path).parent == tmp_path for path in (args.yolov7_model, args.yolov7_repo, args.owlv2_model))


def test_order_is_top_edge_then_yolov7_staircases_others():
    router, _, _ = _router(yolov7=[_box("chair", 0.9, 0.5), _box("chair", 0.8, 0.2)],
                           owlv2=[_box("cabinet", 0.7, 0.2), _box(STAIRCASES, 0.6, 0.2), _box("cabinet", 0.5, 0.1)])
    router.set_prompts(["chair", "cabinet", STAIRCASES])
    assert [(d.label, d.score) for d in router.detect(FRAME)] == [
        ("cabinet", 0.5), ("chair", 0.8), (STAIRCASES, 0.6), ("cabinet", 0.7), ("chair", 0.9)]


def test_labels_are_the_callers_prompts_and_boxes_are_pixels():
    router, closed, opened = _router(yolov7=[_box("tv", 0.6), _box("couch", 0.7)], owlv2=[_box("chest_of_drawers", 0.4)])
    router.set_prompts(["tv_monitor", "chest of drawers", "sofa", "couch"])
    assert closed.prompt_history[-1] == ["tv", "couch"] and opened.prompt_history[-1] == ["chest_of_drawers", STAIRCASES]
    detections = router.detect(FRAME)
    assert sorted(d.label for d in detections) == ["chest of drawers", "sofa", "tv_monitor"]   # the first prompt names a class
    assert all(d.bbox_xyxy == (64, 96, 320, 240) and (d.frame_w, d.frame_h) == (640, 480) for d in detections)
    # YOLOv7 keeps a COCO name that merely contains a prompt (upstream's filter); it was not asked for and is not returned.
    loose, _, _ = _router(yolov7=[_box("hot dog", 0.9), _box("dog", 0.8)], answer_all=True)
    loose.set_prompts(["dog"])
    assert [d.label for d in loose.detect(FRAME)] == ["dog"] and loose.diagnostics()["unrequested"] == 1


def test_configurations_reject_what_upstream_never_runs():
    with pytest.raises(ValueError):
        Yolov7Config(device="cpu")                           # float16 on CPU: no implicit fallback
    with pytest.raises(ValueError):
        Owlv2Config(device="cpu")
    with pytest.raises(ValueError):
        Yolov7Config(model_sha256="abc")
    with pytest.raises(ValueError):
        PigeonDetectorConfig(target_gate=1.5)
    assert Yolov7Config(device="cpu", dtype="float32").conf_thresh == 0.25 and Yolov7Config().iou_thresh == 0.45
    config = PigeonDetectorConfig()
    assert (config.owlv2.conf_thresh, config.target_gate, config.stairs_gate, config.multi_floor) == (0.20, 0.30, 0.15, True)
    assert config.conf_thresh == 0.20 and config.device == "cuda:0"
    with pytest.raises(RuntimeError):
        PigeonDetector(config).detect(FRAME)                 # prompts first
    with pytest.raises(FileNotFoundError):                   # nothing is downloaded, and torch is not needed to say so
        Yolov7Detector(Yolov7Config(model_path="/nonexistent/yolov7-e6e.pt"))._ensure_model()
    with pytest.raises(FileNotFoundError):
        Owlv2Detector(Owlv2Config(model_path="/nonexistent/owlv2"))._ensure_model()


def test_registry_cli_and_preset_carry_pigeons_mp3d_values():
    assert isinstance(default_detection_registry().create("pigeon"), PigeonDetector)
    args = parse_args(["--config", str(PRESET)])
    assert (args.backend, args.conf, args.iou, args.imgsz, args.dtype) == ("pigeon", 0.25, 0.45, 640, "float16")
    assert (args.owlv2_conf, args.pigeon_target_gate, args.pigeon_stairs_gate, args.pigeon_multi_floor) == (0.2, 0.3, 0.15, True)
    assert args.model == args.yolov7_model and "~" not in args.yolov7_model + args.yolov7_repo + args.owlv2_model
    classes = args.classes.split(",")
    assert sorted(classes) == sorted([detector_class(c) for c in MP3D_CATEGORIES] + [STAIRCASES])
    config = pigeon_config(args)
    assert (config.yolov7.conf_thresh, config.yolov7.iou_thresh, config.owlv2.conf_thresh) == (0.25, 0.45, 0.2)
    assert len(config.yolov7.model_sha256) == 64 and config.owlv2.input_height == 480 and config.owlv2.input_width == 640
    assert parse_args(["--config", str(PRESET), "--no-pigeon-multi-floor"]).pigeon_multi_floor is False
    with pytest.raises(SystemExit):
        parse_args(["--backend", "pigeon", "--yolov7-model", "/tmp/y.pt", "--yolov7-repo", "/tmp/y", "--conf", "0.25"])


def test_owlv2_input_is_padded_with_gray_as_transformers_4_49_did():
    pytest.importorskip("scipy")
    from sparx_agency.core.mapping.detection.owlv2_preprocess import owlv2_pixel_values

    mean, std = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
    frame = np.full((480, 640, 3), 255, dtype=np.uint8)
    values = owlv2_pixel_values(frame, 480, 640, mean, std)
    assert values.shape == (1, 3, 480, 640) and values.dtype == np.float32
    # A 640 x 480 frame fills the upper three quarters of the padded square; the rest is gray, not black.
    for channel in range(3):
        assert np.allclose(values[0, channel, :350], (1.0 - mean[channel]) / std[channel], atol=1e-5)
        assert np.allclose(values[0, channel, 370:], (0.5 - mean[channel]) / std[channel], atol=1e-5)
    with pytest.raises(ValueError):
        owlv2_pixel_values(frame.astype(np.float32), 480, 640, mean, std)
