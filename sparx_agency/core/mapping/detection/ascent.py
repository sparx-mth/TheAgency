"""ASCENT's MP3D detection protocol, using the existing local D-FINE and GroundingDINO models."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from sparx_agency.core.mapping.detection.ascent_vocabulary import (
    CAPTION, COCO, COCO_SCORE, GOALS, LABELS, OPEN_SCORE, STAIR_SCORE)
from sparx_agency.core.mapping.detection.closed_open import ClosedOpenConfig, ClosedOpenDetector
from sparx_agency.core.mapping.detection.dfine import DFineConfig, DFineDetector
from sparx_agency.core.mapping.detection.grounding_dino import GroundingDinoConfig, GroundingDinoDetector
from sparx_agency.core.mapping.detection.llmdet_postprocess import validate_prompts


class _CaptionDetector(GroundingDinoDetector):
    def _prepare_queries(self, prompts, tokenizer, max_tokens):
        queries = super()._prepare_queries(prompts, tokenizer, max_tokens)
        if len(queries) != 1:
            raise ValueError("ASCENT requires the complete MP3D caption in one inference")
        caption, labels, groups = queries[0]
        return [(caption.rstrip(), labels, groups)]

    def preprocessing(self):
        return dict(super().preprocessing(), nms="none; mask each retained target box")


class AscentDetector(ClosedOpenDetector):
    """Request scope controls returned labels, never the main inference caption.

    ASCENT 8f7bbf90 map_controller.py:694-721: both detectors run, including
    `stair` in the main open query. Only a mixed target with no qualifying
    closed detection is retried using the caption without stair.
    """

    def __init__(self, config=None, *, closed_detector=None, open_detector=None):
        if config is None:
            closed = DFineConfig(model_path="models/objnav/dfine-xlarge-obj2coco", conf_thresh=COCO_SCORE)
            config = ClosedOpenConfig(closed, open_vocab_config=GroundingDinoConfig(device=closed.device, conf_thresh=OPEN_SCORE))
        if (config.open_vocab_backend != "grounding_dino"
                or config.closed_conf_thresh != COCO_SCORE or config.open_conf_thresh != OPEN_SCORE):
            raise ValueError("ascent requires D-FINE at 0.80 and GroundingDINO at 0.40")
        if config.open_vocab_config.chunk_size < len(LABELS) + 1:
            raise ValueError("the ascent caption must fit in one GroundingDINO query")
        if closed_detector is None:
            # HF postprocessing uses > rather than >= on tensor scores. Decode
            # the boundary value too; apply the inclusive gate below.
            lower = float(np.nextafter(np.float32(COCO_SCORE), np.float32(0)))
            closed_detector = DFineDetector(replace(config.closed, conf_thresh=lower))
        if open_detector is None:
            open_detector = _CaptionDetector(config.open_vocab_config)
        super().__init__(config, closed_detector=closed_detector, open_detector=open_detector)
        self._closed_prompts = list(COCO)
        self._open_prompts = list(LABELS) + ["stair"]
        self.closed_detector.set_prompts(self._closed_prompts)
        self.open_detector.set_prompts(self._open_prompts)

    def set_prompts(self, prompts):
        # /detect/scoped supplies a subset of the benchmark's normal allowlist.
        # Keep `framed photograph` in the caption, but emit `picture` on that wire.
        self._prompts = validate_prompts(prompts)

    def detect(self, rgb):
        if not self._prompts:
            raise RuntimeError("set_prompts must select the output labels before detection")
        closed = self.closed_detector.detect(rgb)
        opened = self.open_detector.detect(rgb)
        returned = []
        for category, names in GOALS.items():
            aliases = names.split("|")
            allowed = [n for n in (*aliases, category.replace("_", " ")) if n in self._prompts]
            if not allowed:
                continue
            has_closed = any(n in COCO for n in aliases)
            selected = [d for d in closed if d.label in aliases and d.score >= COCO_SCORE] if has_closed else []
            if not selected and any(n not in COCO for n in aliases):
                candidates = self._mixed_retry(rgb) if has_closed else opened
                selected = [d for d in candidates if d.label in aliases and d.score >= OPEN_SCORE]
            returned.extend(replace(d, label=d.label if d.label in allowed else allowed[0]) for d in selected)
        stair = next((p for p in ("stairs", "staircase") if p in self._prompts), None)
        if stair:
            returned.extend(replace(d, label=stair) for d in opened if d.label == "stair" and d.score >= STAIR_SCORE)
        return sorted(returned, key=lambda d: d.score, reverse=True)

    def _mixed_retry(self, rgb):
        try:
            self.open_detector.set_prompts(LABELS)
            return self.open_detector.detect(rgb)
        finally:
            self.open_detector.set_prompts(self._open_prompts)

    def preprocessing(self):
        return dict(super().preprocessing(), routing="ASCENT MP3D: filter by episode goal after inference",
                    caption=CAPTION + " stair .", mixed_fallback_caption=CAPTION,
                    goal_names=dict(GOALS), stair_threshold=STAIR_SCORE)
