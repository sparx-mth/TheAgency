"""ASCENT's native D-FINE-X behind the existing pixel-box detector interface."""
from __future__ import annotations

from collections import Counter

import numpy as np

from sparx_agency.core.common.types.perception import Detection2D
from sparx_agency.core.mapping.detection.ascent_releases import DFINE
from sparx_agency.core.mapping.detection.ascent_vocabulary import OPEN_SCORE
from sparx_agency.core.mapping.detection.dfine import DFineDetector, coco_label_for_prompt
from sparx_agency.core.mapping.detection.pigeon_classes import COCO_CLASSES

# The deployed native postprocessor returns contiguous COCO-80 label indices,
# as in ASCENT's pinned VLFM. Reuse the service's existing prompt alias decoder.
_LABELS = {i: coco_label_for_prompt(label) for i, label in enumerate(COCO_CLASSES)}


class AscentDFineDetector(DFineDetector):
    support_label = None

    def _support(self, labels, boxes, scores, width, height):
        """Return raw candidates for corroboration, never standalone detections. O(queries)."""
        if self.support_label is None:
            return []
        pick = (labels == COCO_CLASSES.index(self.support_label)) & (scores >= OPEN_SCORE)
        found = []
        for box, score in zip(boxes[pick].tolist(), scores[pick].tolist()):
            xyxy = self._clamp_box(box, width, height)
            if xyxy[0] < xyxy[2] and xyxy[1] < xyxy[3]:
                found.append(Detection2D(self.support_label, float(score), xyxy, width, height))
        return found

    def _ensure_model(self):
        if self._model is None:
            path = DFINE.verify_checkpoint(self.cfg.model_path)
            loader, config = DFINE.import_loader(path.parent, "src.core")
            import torch

            cfg = loader.YAMLConfig(str(config))
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False  # no separate backbone download
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            state = checkpoint.get("ema", {}).get("module", checkpoint.get("model"))
            cfg.model.load_state_dict(state, strict=True)
            self._model = cfg.model.deploy().eval().to(self.cfg.device)
            self._processor = cfg.postprocessor.deploy()
        return self._model

    def detect(self, rgb):
        import torch
        from PIL import Image
        from torchvision.transforms import functional as F

        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError("ASCENT expects non-empty HxWx3 uint8 RGB")
        h, w = image.shape[:2]
        model = self._ensure_model()
        pixels = F.to_tensor(F.resize(Image.fromarray(image), [640, 640])).unsqueeze(0).to(self.cfg.device)
        with torch.inference_mode():
            labels, boxes, scores = self._processor(model(pixels), torch.tensor([[w, h]], device=self.cfg.device))
        keep = scores >= self.cfg.conf_thresh
        self.support = self._support(labels, boxes, scores, w, h)
        self.below_gate = dict(Counter(_LABELS.get(int(i), "unmapped") for i in labels[~keep].tolist()))
        raw = {"labels": labels[keep], "boxes": boxes[keep], "scores": scores[keep]}
        return self._decode_detections(raw, _LABELS, w, h)

    def preprocessing(self):
        return {"input": "RGB -> PIL resize 640x640 -> ToTensor", "closed_set": "native COCO-80",
                "active_coco_map": self.coco_to_prompt, "config": DFINE.config}
