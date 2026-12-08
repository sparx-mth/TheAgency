"""ASCENT GroundingDINO inference (model_api/grounding_dino_out.py at 8f7bbf90)."""
from __future__ import annotations

import numpy as np

from sparx_agency.core.common.math.bbox import clip_xyxy
from sparx_agency.core.common.types.perception import Detection2D
from sparx_agency.core.mapping.detection.grounding_dino import GroundingDinoDetector


BOX_GATE, TEXT_GATE = 0.35, 0.25


class AscentGroundingDetector(GroundingDinoDetector):
    """Use the HF Swin-T weights and library phrase decoder; never resize to 800px."""

    def _prepare_queries(self, prompts, tokenizer, max_tokens):
        queries = super()._prepare_queries(prompts, tokenizer, max_tokens)
        if len(queries) != 1:
            raise ValueError("ASCENT requires the complete MP3D caption in one inference")
        caption, labels, groups = queries[0]
        return [(caption.rstrip(), labels, groups)]

    def warmup(self):
        self.detect(np.zeros((480, 640, 3), dtype=np.uint8))

    def detect(self, rgb):
        import torch

        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError("ASCENT expects non-empty HxWx3 uint8 RGB")
        model = self._ensure_model()
        if tuple(model.config.backbone_config.depths) != (2, 2, 6, 2):
            raise ValueError("ASCENT requires GroundingDINO Swin-T OGC, not GroundingDINO Base")
        (caption, labels, _), = self._queries
        h, w = image.shape[:2]
        with torch.inference_mode():
            inputs = self._processor(images=np.ascontiguousarray(image), text=caption, do_resize=False,
                                     return_tensors="pt", truncation=False).to(self.cfg.device)
            if tuple(inputs["pixel_values"].shape[-2:]) != (h, w):
                raise RuntimeError("ASCENT grounding changed the capture resolution")
            inputs["pixel_values"] = inputs["pixel_values"].to(getattr(torch, self.cfg.dtype))
            found = self._processor.post_process_grounded_object_detection(
                model(**inputs), input_ids=inputs["input_ids"], threshold=BOX_GATE,
                text_threshold=TEXT_GATE, target_sizes=[(h, w)])[0]
        return phrase_boxes(found["text_labels"], found["scores"].tolist(), found["boxes"].tolist(), labels, w, h)

    def preprocessing(self):
        return dict(super().preprocessing(), backbone="Swin-T OGC", size_override="native RGB; no resize",
                    weight_loading="direct aliases to the saved Swin-T decoder; values verified",
                    score="max token probability; exact decoded phrase", box_threshold=BOX_GATE,
                    text_threshold=TEXT_GATE, nms="none; mask each retained target box")


def phrase_boxes(phrases, scores, boxes, labels, width, height):
    """Keep exact caption labels in detector order, one phrase per proposal."""
    out = []
    for phrase, score, box in zip(phrases, scores, boxes):
        label = phrase.replace(".", "")
        if label not in labels:
            continue
        bound = tuple(round(v) for v in clip_xyxy(box, width, height))
        if bound[0] < bound[2] and bound[1] < bound[3]:
            out.append(Detection2D(label, float(score), bound, width, height))
    return out

