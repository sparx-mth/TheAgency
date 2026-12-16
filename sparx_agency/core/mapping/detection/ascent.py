"""ASCENT's MP3D detection protocol with its original native detector releases."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import os
from pathlib import Path

from sparx_agency.core.common.math.bbox import iou
from sparx_agency.core.mapping.detection.ascent_dfine import AscentDFineDetector
from sparx_agency.core.mapping.detection.ascent_grounding import AscentGroundingDetector
from sparx_agency.core.mapping.detection.ascent_releases import DFINE, GROUNDING_DINO, NATIVE_DIR
from sparx_agency.core.mapping.detection.ascent_vocabulary import (
    AGREEMENT_IOU, AGREEMENT_LABELS, BENCH_QUERY, CAPTION, COCO, COCO_SCORE, GOALS, LABELS, OPEN_SCORE,
    STAIR_SCORE, agreement_mode)
from sparx_agency.core.mapping.detection.closed_open import ClosedOpenConfig, ClosedOpenDetector
from sparx_agency.core.mapping.detection.dfine import DFineConfig, coco_label_for_prompt
from sparx_agency.core.mapping.detection.grounding_dino import GroundingDinoConfig
from sparx_agency.core.mapping.detection.llmdet_postprocess import validate_prompts

PICTURE_RETRY = "picture-only on framed/weak photograph cue; IoU >= 0.5 with cue, < 0.5 with competing box"
FOCUSED_QUERIES = {
    'counter': ('countertop', 'kitchen counter', 'bathroom counter'),
    'chest_of_drawers': ('dresser', 'chest of drawers', 'nightstand'),
    'shower': ('shower stall', 'shower enclosure', 'shower'),
}


class AscentDetector(ClosedOpenDetector):
    """Request scope controls returned labels, never the main inference caption.

    ASCENT 8f7bbf90 map_controller.py:694-721: both detectors run, including
    `stair` in the main open query. Preserve the mixed-table fallback. The
    household picture adaptation makes at most one localized retry per request.
    """

    def __init__(self, config=None, *, closed_detector=None, open_detector=None):
        if config is None:
            root = Path(os.environ.get("MODELS") or Path.home() / "models" / "objnav") / NATIVE_DIR
            closed = DFineConfig(model_path=str(root / DFINE.filename), conf_thresh=COCO_SCORE)
            config = ClosedOpenConfig(closed, open_vocab_config=GroundingDinoConfig(
                model_path=str(root / GROUNDING_DINO.filename), device=closed.device, conf_thresh=OPEN_SCORE))
        # D-FINE's published postprocessor keeps up to 300 queries, not the
        # generic detector service's 100-box cap. DINO has no extra top-k.
        config = replace(config, closed=replace(config.closed, max_det=300))
        if (config.open_vocab_backend != "grounding_dino"
                or config.closed_conf_thresh != COCO_SCORE or config.open_conf_thresh != OPEN_SCORE):
            raise ValueError("ascent requires D-FINE at 0.80 and GroundingDINO at 0.40")
        if config.open_vocab_config.chunk_size < len(LABELS) + 1:
            raise ValueError("the ascent caption must fit in one GroundingDINO query")
        if config.closed.dtype != "float32" or config.open_vocab_config.dtype != "float32":
            raise ValueError("ASCENT's native detectors run in float32; no weight casting")
        if closed_detector is None:
            closed_detector = AscentDFineDetector(config.closed)
        if open_detector is None:
            open_detector = AscentGroundingDetector(config.open_vocab_config)
        super().__init__(config, closed_detector=closed_detector, open_detector=open_detector)
        self.agreement = agreement_mode()
        self.focused = FOCUSED_QUERIES if os.environ.get('MP3D_FOCUSED_RETRY') == '1' else {}
        self._closed_prompts = list(COCO)
        self._open_prompts = list(LABELS) + ["stair"]
        self.closed_detector.set_prompts(self._closed_prompts)
        self.open_detector.set_prompts(self._open_prompts)

    def set_prompts(self, prompts):
        # /detect/scoped supplies a subset of the benchmark's normal allowlist.
        # Keep `framed photograph` in the caption, but emit `picture` on that wire.
        self._prompts = validate_prompts(prompts)
        self._scope = {}
        for category, names in GOALS.items():
            aliases = names.split("|")
            allowed = [n for n in (*aliases, category.replace("_", " ")) if n in self._prompts]
            if allowed:
                self._scope[category] = aliases, allowed
        goal = next(iter(self._scope)) if len(self._scope) == 1 else None
        self._corroborate = goal if goal in AGREEMENT_LABELS and self.agreement in ('both', goal) else None
        if isinstance(self.closed_detector, AscentDFineDetector):
            self.closed_detector.support_label = AGREEMENT_LABELS.get(self._corroborate)

    def detect(self, rgb):
        if not self._prompts:
            raise RuntimeError("set_prompts must select the output labels before detection")
        closed = self.closed_detector.detect(rgb)
        opened = self.open_detector.detect(rgb)
        main_log = getattr(self.open_detector, "decode_log", {})
        hints = list(getattr(self.open_detector, "picture_hints", ()))
        hints.extend(d.bbox_xyxy for d in opened if d.label == GOALS["picture"] and d.score < OPEN_SCORE)
        returned = []
        retried = False
        filters = {}
        retry_log = {"called": False, "cues": len(hints)}
        below = getattr(self.closed_detector, 'below_gate', {})  # canonical D-FINE names, not wire prompts
        for category, (aliases, allowed) in self._scope.items():
            canonical = {coco_label_for_prompt(n) for n in aliases if n in COCO}
            has_closed = bool(canonical)
            selected = [d for d in closed if d.label in aliases and d.score >= COCO_SCORE] if has_closed else []
            gate = filters[category] = {"closed_below": sum(below.get(n, 0) for n in canonical), "open_below": 0}
            sources = ['closed'] * len(selected)
            if not selected and any(n not in COCO for n in aliases):
                candidates = self._open_query(rgb, LABELS) if has_closed else opened
                retried |= has_closed
                gate["open_below"] = sum(d.label in aliases and d.score < OPEN_SCORE for d in candidates)
                indices = [i for i, d in enumerate(candidates) if d.label in aliases and d.score >= OPEN_SCORE]
                selected = [candidates[i] for i in indices]
                direct = set(main_log.get('photograph_indices', ())) if category == 'picture' else set()
                sources = ['photograph_alias' if i in direct else 'mixed_retry' if has_closed else 'open' for i in indices]
                if category == "picture" and len(self._scope) == 1 and not selected and hints:
                    selected = self._picture_retry(rgb, closed, opened, hints, retry_log)
                    sources = ['picture_retry'] * len(selected)
                if not selected and len(self._scope) == 1 and category in self.focused:
                    query = self.focused[category]
                    gate['focused_query'] = list(query)
                    selected = [d for d in self._open_query(rgb, query)
                                if d.label in query and d.score >= OPEN_SCORE]
                    gate['focused_labels'] = [d.label for d in selected]
                    sources = ['focused_retry'] * len(selected)
                if has_closed:
                    gate["mixed_decode"] = getattr(self.open_detector, "decode_log", {})
            if not selected and self._corroborate == category:
                selected = self._agreement(rgb, category, closed, opened, gate)
                sources = ['agreement'] * len(selected)
            gate.update(accepted=len(selected), sources=sources)
            returned.extend(replace(d, label=d.label if d.label in allowed else allowed[0]) for d in selected)
        stair = next((p for p in ("stairs", "staircase") if p in self._prompts), None)
        if stair:
            returned.extend(replace(d, label=stair) for d in opened if d.label == "stair" and d.score >= STAIR_SCORE)
        self._last_diagnostics = {"mode": "ascent", "closed_count": len(closed), "open_count": len(opened),
                                  "closed_labels": dict(Counter(d.label for d in closed)),
                                  "open_labels": dict(Counter(d.label for d in opened)), "decode": main_log,
                                  "goal_filter": filters, "picture_retry": retry_log,
                                  "mixed_retry": retried, "returned": len(returned)}
        return returned

    def _agreement(self, rgb, category, closed, opened, gate):
        """Require a same-region partner, not a second vote somewhere in the room. O(closed × open)."""
        label = AGREEMENT_LABELS[category]
        support = [d for d in getattr(self.closed_detector, 'support', ())
                   if d.label == label and d.score >= OPEN_SCORE]
        conflicts = [d for d in closed if d.label != label and d.score >= COCO_SCORE]
        support = [d for d in support if not any(iou(d.bbox_xyxy, x.bbox_xyxy) >= AGREEMENT_IOU for x in conflicts)]
        if not support:
            return []
        query = BENCH_QUERY if category == 'seating' else ('sink',)
        candidates = self._open_query(rgb, query) if category == 'seating' else opened
        gate['agreement_query'] = 'bench' if category == 'seating' else 'main'
        for d in sorted(support, key=lambda x: -x.score):
            for partner in candidates:
                if partner.label not in query or partner.score < OPEN_SCORE:
                    continue
                overlap = iou(d.bbox_xyxy, partner.bbox_xyxy)
                if overlap >= AGREEMENT_IOU:
                    gate['agreement'] = dict(closed_label=label, closed_score=d.score, bbox=d.bbox_xyxy,
                                             open_label=partner.label, open_score=partner.score,
                                             open_bbox=partner.bbox_xyxy, iou=overlap)
                    return [d]
        return []

    def _picture_retry(self, rgb, closed, opened, hints, log):
        candidates = self._open_query(rgb, ("picture",))
        passed = [d for d in candidates if d.label == "picture" and d.score >= OPEN_SCORE]
        localized = [d for d in passed if any(iou(d.bbox_xyxy, cue) >= 0.5 for cue in hints)]
        conflicts = [d for d in closed if d.score >= COCO_SCORE] + [
            d for d in opened if d.label != GOALS['picture'] and d.score >= (STAIR_SCORE if d.label == 'stair' else OPEN_SCORE)]
        selected = [d for d in localized if not any(iou(d.bbox_xyxy, c.bbox_xyxy) >= .5 for c in conflicts)]
        log.update(called=True, below=sum(d.score < OPEN_SCORE for d in candidates), off_cue=len(passed) - len(localized),
                   competing=len(localized) - len(selected), accepted=len(selected), decode=getattr(self.open_detector, "decode_log", {}))
        return selected

    def _open_query(self, rgb, labels):
        try:
            self.open_detector.set_prompts(labels)
            return self.open_detector.detect(rgb)
        finally:
            self.open_detector.set_prompts(self._open_prompts)

    def preprocessing(self):
        return dict(super().preprocessing(), routing="ASCENT MP3D: filter by episode goal after inference",
                    caption=CAPTION + " stair .", mixed_fallback_caption=CAPTION,
                    focused_queries={k: list(v) for k, v in self.focused.items()},
                    agreement=self.agreement, agreement_iou=AGREEMENT_IOU, bench_query=list(BENCH_QUERY),
                    goal_names=dict(GOALS), stair_threshold=STAIR_SCORE, picture_retry=PICTURE_RETRY)
