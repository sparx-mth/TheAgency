"""ASCENT's native D-FINE-X behind the existing pixel-box detector interface."""
from __future__ import annotations

from collections import Counter

import numpy as np

from sparx_agency.core.mapping.detection.ascent_releases import DFINE
from sparx_agency.core.mapping.detection.ascent_vocabulary import AscentBox
from sparx_agency.core.mapping.detection.dfine import DFineDetector
from sparx_agency.core.mapping.detection.pigeon_classes import COCO_CLASSES


def proposals(labels, boxes, scores, width, height):
    """Replicate the float32 normalized wire, then the map controller's NumPy scaling."""
    keep = scores > 0.4
    fractions = boxes[keep].copy()
    fractions[:, [0, 2]] /= width
    fractions[:, [1, 3]] /= height
    pixels = fractions * np.array([width, height, width, height])
    return [AscentBox(COCO_CLASSES[int(index)], float(score), (x1, y1, x2, y2), width, height)
            for index, score, (x1, y1, x2, y2) in zip(labels[keep], scores[keep], pixels.tolist())]


class AscentDFineDetector(DFineDetector):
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
        pixels = F.to_tensor(F.resize(Image.fromarray(image).convert('RGB'), [640, 640])).unsqueeze(0).to(self.cfg.device)
        with torch.no_grad():
            labels, boxes, scores = self._processor(model(pixels), torch.tensor([[w, h]], device=self.cfg.device))
        found = proposals(labels.cpu().numpy(), boxes.cpu().numpy(), scores.cpu().numpy(), w, h)
        self.below_gate = dict(Counter(d.label for d in found if d.score < self.cfg.conf_thresh))
        return found  # the inclusive policy cutoff belongs to the router, not the server

    def preprocessing(self):
        return {"input": "RGB -> PIL resize 640x640 -> ToTensor", "closed_set": "native COCO-80",
                "server_gate_exclusive": 0.4, "boxes": "normalized xyxy -> float pixels", "config": DFINE.config}
