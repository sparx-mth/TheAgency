"""ASCENT GroundingDINO inference (model_api/grounding_dino_out.py at 8f7bbf90)."""
from __future__ import annotations

from collections import Counter

import numpy as np

from sparx_agency.core.mapping.detection.ascent_releases import BERT_REVISION, GROUNDING_DINO, bert_directory
from sparx_agency.core.mapping.detection.ascent_vocabulary import AscentBox
from sparx_agency.core.mapping.detection.llmdet_postprocess import validate_prompts
from sparx_agency.core.mapping.interfaces.detection_model import DetectionModel


BOX_GATE, TEXT_GATE = 0.35, 0.25


class AscentGroundingDetector(DetectionModel):
    """Native Swin-T OGC; no Transformers detector conversion or image resizing."""

    def __init__(self, config):
        self.cfg = config
        self._model = self._predict = None
        self._prompts = []

    def set_prompts(self, prompts):
        self._prompts = validate_prompts(prompts)

    @property
    def caption(self):
        return " . ".join(self._prompts) + " ."

    def _ensure_model(self):
        if self._model is None:
            path = GROUNDING_DINO.verify_checkpoint(self.cfg.model_path)
            native, config = GROUNDING_DINO.import_loader(path.parent, "groundingdino.util.inference")
            import torch

            args = native.SLConfig.fromfile(str(config))
            args.device = self.cfg.device
            args.text_encoder_type = str(bert_directory(path.parent).resolve())
            if self.cfg.device.startswith("cuda"):
                from groundingdino import _C  # noqa: F401 -- refuse a CPU-only build before inference
            model = native.build_model(args)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            keys = model.load_state_dict(native.clean_state_dict(checkpoint["model"]), strict=False)
            # Native inference omits the training-only label encoder. In newer
            # BERT versions position_ids is a nonpersistent, deterministic buffer.
            if keys.missing_keys or set(keys.unexpected_keys) - {"label_enc.weight", "bert.embeddings.position_ids"}:
                raise RuntimeError(f"Incomplete GroundingDINO checkpoint load: {keys}")
            self._model, self._predict = model.eval().to(args.device), native.predict
        return self._model

    def warmup(self):
        self.detect(np.zeros((480, 640, 3), dtype=np.uint8))

    def detect(self, rgb):
        import torch
        from torchvision.ops import box_convert
        from torchvision.transforms import functional as F

        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError("ASCENT expects non-empty HxWx3 uint8 RGB")
        if not self._prompts:
            raise RuntimeError("set_prompts must select the grounding caption")
        model = self._ensure_model()
        h, w = image.shape[:2]
        with torch.inference_mode():
            tensor = F.normalize(F.to_tensor(np.ascontiguousarray(image)), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            boxes, scores, phrases = self._predict(model, tensor, self.caption, BOX_GATE, TEXT_GATE, device=self.cfg.device)
            xyxy = box_convert(boxes, "cxcywh", "xyxy").cpu().numpy() * np.array([w, h, w, h])
        self.decode_log = {}
        return phrase_boxes(phrases, scores.tolist(), xyxy.tolist(), self._prompts, w, h, log=self.decode_log)

    def preprocessing(self):
        return dict(backbone="Swin-T OGC", size_override="native RGB; no resize", captions=[self.caption],
                    config=GROUNDING_DINO.config, bert_revision=BERT_REVISION,
                    score="max token probability; exact phrase", box_threshold=BOX_GATE,
                    text_threshold=TEXT_GATE, nms="none; mask each retained target box")


def phrase_boxes(phrases, scores, boxes, labels, width, height, *, log=None):
    """Exact VLFM filter_by_class; native predict already removes periods."""
    out = []
    rejected = Counter()
    for label, score, box in zip(phrases, scores, boxes):
        if label not in labels:
            rejected[label] += 1
            continue
        x1, y1, x2, y2 = map(float, box)
        out.append(AscentBox(label, float(score), (x1, y1, x2, y2), width, height))
    if log is not None:
        log.update(raw=len(phrases), rejected_labels=dict(rejected))
    return out

