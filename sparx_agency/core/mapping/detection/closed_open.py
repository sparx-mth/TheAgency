"""Closed-set COCO + open-vocabulary detector router (VLFM / ASCENT pattern).

Routes COCO-covered target prompts exclusively to a closed-set detector (D-FINE)
and non-COCO prompts exclusively to an open-vocabulary detector (Grounding DINO,
LLMDet, or YOLO-World). Neither branch runs when it owns zero active prompts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from sparx_agency.core.common.types.perception import Detection2D
from sparx_agency.core.mapping.detection.dfine import DFineConfig, DFineDetector, coco_label_for_prompt
from sparx_agency.core.mapping.interfaces.detection_model import DetectionModel

_VALID_OPEN_BACKENDS = ("grounding_dino", "llmdet", "yolo_world")


def split_prompts_closed_open(
    prompts: Sequence[str],
    closed_matcher: Callable[[str], Optional[str]] = coco_label_for_prompt,
) -> Tuple[List[str], List[str]]:
    """Partition prompts into ``(closed_prompts, open_prompts)`` preserving order."""
    closed: List[str] = []
    open_vocab: List[str] = []
    for raw in prompts:
        prompt = str(raw).strip()
        if not prompt:
            continue
        if closed_matcher(prompt) is not None:
            closed.append(prompt)
        else:
            open_vocab.append(prompt)
    return closed, open_vocab


@dataclass(frozen=True)
class ClosedOpenConfig:
    """Configuration pairing a closed-set COCO detector with an open-vocab fallback."""

    closed: DFineConfig = DFineConfig()
    open_vocab_backend: str = "grounding_dino"
    open_vocab_config: Optional[object] = None

    def __post_init__(self) -> None:
        if self.open_vocab_backend not in _VALID_OPEN_BACKENDS:
            raise ValueError(
                "open_vocab_backend must be one of %s, got %r"
                % (_VALID_OPEN_BACKENDS, self.open_vocab_backend)
            )

    @property
    def device(self) -> str:
        return self.closed.device

    @property
    def closed_conf_thresh(self) -> float:
        return self.closed.conf_thresh

    @property
    def open_conf_thresh(self) -> Optional[float]:
        if self.open_vocab_config is None:
            return None
        thresh = getattr(self.open_vocab_config, "conf_thresh", None)
        return None if thresh is None else float(thresh)

    @property
    def conf_thresh(self) -> float:
        open_thresh = self.open_conf_thresh
        if open_thresh is None:
            return self.closed.conf_thresh
        return min(self.closed.conf_thresh, open_thresh)


class ClosedOpenDetector(DetectionModel):
    """Route COCO prompts to ``closed`` and non-COCO prompts to ``open_vocab``."""

    def __init__(
        self,
        config: Optional[ClosedOpenConfig] = None,
        *,
        closed_detector: Optional[DetectionModel] = None,
        open_detector: Optional[DetectionModel] = None,
        closed_matcher: Callable[[str], Optional[str]] = coco_label_for_prompt,
    ) -> None:
        self._cfg = config or ClosedOpenConfig()
        self._closed_matcher = closed_matcher
        self._closed = closed_detector if closed_detector is not None else DFineDetector(self._cfg.closed)
        self._open = open_detector if open_detector is not None else self._build_open_detector(self._cfg)
        self._prompts: List[str] = []
        self._closed_prompts: List[str] = []
        self._open_prompts: List[str] = []
        self._last_diagnostics: Dict[str, object] = {}

    @staticmethod
    def _build_open_detector(cfg: ClosedOpenConfig) -> DetectionModel:
        if cfg.open_vocab_backend == "grounding_dino":
            from sparx_agency.core.mapping.detection.grounding_dino import GroundingDinoDetector
            return GroundingDinoDetector(cfg.open_vocab_config)
        if cfg.open_vocab_backend == "llmdet":
            from sparx_agency.core.mapping.detection.llmdet import LlmDetDetector
            return LlmDetDetector(cfg.open_vocab_config)
        from sparx_agency.core.mapping.detection.yolo_world import YoloWorldDetector
        return YoloWorldDetector(cfg.open_vocab_config)

    @property
    def cfg(self) -> ClosedOpenConfig:
        return self._cfg

    @property
    def closed_detector(self) -> DetectionModel:
        return self._closed

    @property
    def open_detector(self) -> DetectionModel:
        return self._open

    @property
    def prompts(self) -> List[str]:
        return list(self._prompts)

    @property
    def closed_prompts(self) -> List[str]:
        return list(self._closed_prompts)

    @property
    def open_prompts(self) -> List[str]:
        return list(self._open_prompts)

    def set_prompts(self, prompts: Sequence[str]) -> None:
        closed_p, open_p = split_prompts_closed_open(prompts, self._closed_matcher)
        if not closed_p and not open_p:
            raise ValueError("set_prompts requires at least one non-empty prompt")
        if closed_p:
            self._closed.set_prompts(closed_p)
        if open_p:
            self._open.set_prompts(open_p)
        self._prompts = [str(p).strip() for p in prompts if str(p).strip()]
        self._closed_prompts = closed_p
        self._open_prompts = open_p

    def warmup(self) -> None:
        if self._closed_prompts:
            if hasattr(self._closed, "warmup"):
                self._closed.warmup()
            else:
                self._closed.detect(np.zeros((64, 64, 3), dtype=np.uint8))
        if self._open_prompts:
            if hasattr(self._open, "warmup"):
                self._open.warmup()
            else:
                self._open.detect(np.zeros((64, 64, 3), dtype=np.uint8))

    def detect(self, rgb: np.ndarray) -> List[Detection2D]:
        if not self._prompts:
            raise RuntimeError("set_prompts() must be called before detect()")
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected HxWx3 RGB array, got shape %s" % (rgb.shape,))
        closed_dets = self._closed.detect(rgb) if self._closed_prompts else []
        open_dets = self._open.detect(rgb) if self._open_prompts else []
        self._last_diagnostics = {
            "mode": "closed_open",
            "open_vocab_backend": self._cfg.open_vocab_backend,
            "closed_prompts": list(self._closed_prompts),
            "open_prompts": list(self._open_prompts),
            "closed_count": len(closed_dets),
            "open_count": len(open_dets),
        }
        merged = list(closed_dets) + list(open_dets)
        merged.sort(key=lambda d: d.score, reverse=True)
        return merged

    def diagnostics(self) -> Dict[str, object]:
        return dict(self._last_diagnostics)

    def preprocessing(self) -> Dict[str, object]:
        info: Dict[str, object] = {
            "routing": "COCO prompts -> closed-set D-FINE; non-COCO prompts -> open-vocab",
            "open_vocab_backend": self._cfg.open_vocab_backend,
            "closed_prompts": list(self._closed_prompts),
            "open_prompts": list(self._open_prompts),
        }
        if hasattr(self._closed, "preprocessing"):
            info["closed"] = self._closed.preprocessing()
        if hasattr(self._open, "preprocessing"):
            info["open_vocab"] = self._open.preprocessing()
        return info
