"""Unit tests for closed-set D-FINE and closed+open detector routing (zero torch)."""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pytest

from sparx_agency.core.common.types.perception import Detection2D
from sparx_agency.core.mapping.detection.closed_open import (
    ClosedOpenConfig,
    ClosedOpenDetector,
    split_prompts_closed_open,
)
from sparx_agency.core.mapping.detection.dfine import (
    DFineConfig,
    DFineDetector,
    coco_label_for_prompt,
)
from sparx_agency.core.mapping.detection.registry import default_detection_registry
from sparx_agency.core.mapping.interfaces.detection_model import DetectionModel
from sparx_agency.tasks.mapping.scene_graph.serve.detector_args import parse_args


class _StubDetector(DetectionModel):
    def __init__(self, score: float = 0.8) -> None:
        self.score = score
        self.prompt_history: List[List[str]] = []
        self.calls: int = 0
        self._prompts: List[str] = []

    def set_prompts(self, prompts: Sequence[str]) -> None:
        self._prompts = list(prompts)
        self.prompt_history.append(list(prompts))

    def detect(self, rgb: np.ndarray) -> List[Detection2D]:
        self.calls += 1
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        return [
            Detection2D(label=p, score=self.score, bbox_xyxy=(1, 2, w - 1, h - 1), frame_w=w, frame_h=h)
            for p in self._prompts
        ]


def test_hm3d_and_mp3d_coco_routing_matches_expected_split():
    """All 6 HM3D targets route to COCO; non-COCO MP3D targets stay open-vocab."""
    hm3d_queries = ["chair", "bed", "potted plant", "toilet", "tv", "couch"]
    closed_hm3d, open_hm3d = split_prompts_closed_open(hm3d_queries)
    assert closed_hm3d == hm3d_queries
    assert open_hm3d == []

    assert coco_label_for_prompt("tv_monitor") == "tvmonitor"
    assert coco_label_for_prompt("table") == "diningtable"
    assert coco_label_for_prompt("houseplant") == "pottedplant"

    mp3d_non_coco = ["picture", "cabinet", "cushion", "chest_of_drawers", "fireplace", "towel", "stairs"]
    closed_mp3d, open_mp3d = split_prompts_closed_open(mp3d_non_coco)
    assert closed_mp3d == []
    assert open_mp3d == mp3d_non_coco


def test_dfine_config_and_non_coco_short_circuit():
    """DFineDetector validates config, deduplicates aliases, and skips inference for non-COCO prompts."""
    with pytest.raises(ValueError):
        DFineConfig(model_path="")
    with pytest.raises(ValueError):
        DFineConfig(conf_thresh=1.5)
    with pytest.raises(ValueError):
        DFineConfig(dtype="int8")

    det = DFineDetector(DFineConfig(device="cpu"))
    det.set_prompts(["couch", "sofa", "picture"])
    assert det.coco_to_prompt == {"sofa": "couch"}

    det.set_prompts(["picture", "stairs"])
    assert det.coco_to_prompt == {}
    # Must return [] without attempting to load torch or model weights.
    assert det.detect(np.zeros((32, 32, 3), dtype=np.uint8)) == []


def test_closed_open_routes_exclusively_and_skips_unused_branch():
    """Each branch runs only when it owns at least one active prompt."""
    closed_stub = _StubDetector(score=0.91)
    open_stub = _StubDetector(score=0.62)
    router = ClosedOpenDetector(closed_detector=closed_stub, open_detector=open_stub)
    rgb = np.zeros((48, 64, 3), dtype=np.uint8)

    router.set_prompts(["chair", "couch"])
    dets = router.detect(rgb)
    assert [d.label for d in dets] == ["chair", "couch"]
    assert closed_stub.calls == 1 and open_stub.calls == 0

    router.set_prompts(["picture", "stairs"])
    dets = router.detect(rgb)
    assert [d.label for d in dets] == ["picture", "stairs"]
    assert closed_stub.calls == 1 and open_stub.calls == 1

    router.set_prompts(["bed", "picture"])
    dets = router.detect(rgb)
    assert [d.label for d in dets] == ["bed", "picture"]
    assert closed_stub.calls == 2 and open_stub.calls == 2
    assert router.diagnostics()["closed_prompts"] == ["bed"]
    assert router.diagnostics()["open_prompts"] == ["picture"]


def test_registry_and_cli_support_dfine_and_closed_open():
    """Registry constructs both backends lazily and CLI parses their flags strictly."""
    reg = default_detection_registry()
    assert isinstance(reg.create("dfine"), DFineDetector)
    assert isinstance(reg.create("closed_open"), ClosedOpenDetector)

    with pytest.raises(ValueError):
        ClosedOpenConfig(open_vocab_backend="bogus")

    args = parse_args([
        "--backend", "closed_open",
        "--dfine-model", "/tmp/dfine",
        "--open-backend", "grounding_dino",
        "--grounding-model", "/tmp/gdino",
        "--conf", "0.35",
        "--dfine-conf", "0.45",
        "--device", "cpu",
    ])
    assert args.backend == "closed_open"
    assert args.dfine_model == "/tmp/dfine"
    assert args.model == "/tmp/gdino"
    assert args.dfine_conf == pytest.approx(0.45)

    with pytest.raises(SystemExit):
        parse_args(["--backend", "closed_open", "--grounding-model", "/tmp/gdino", "--conf", "0.35"])


def test_closed_open_config_exposes_independent_closed_and_open_thresholds():
    """Closed-set D-FINE and open-vocab thresholds remain independent per detector."""
    from types import SimpleNamespace

    cfg = ClosedOpenConfig(
        closed=DFineConfig(conf_thresh=0.50),
        open_vocab_backend="grounding_dino",
        open_vocab_config=SimpleNamespace(conf_thresh=0.05),
    )
    assert cfg.closed_conf_thresh == pytest.approx(0.50)
    assert cfg.open_conf_thresh == pytest.approx(0.05)
    assert cfg.conf_thresh == pytest.approx(0.05)

    default_cfg = ClosedOpenConfig(closed=DFineConfig(conf_thresh=0.45))
    assert default_cfg.closed_conf_thresh == pytest.approx(0.45)
    assert default_cfg.open_conf_thresh is None
    assert default_cfg.conf_thresh == pytest.approx(0.45)
