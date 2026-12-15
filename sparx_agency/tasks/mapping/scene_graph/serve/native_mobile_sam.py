"""Opt-in native MobileSAM for the MP3D pruning comparison, not a detector or policy change."""
from importlib import import_module
from pathlib import Path
import subprocess
import sys

import numpy as np

from sparx_agency.core.mapping.interfaces.segmentation_model import SegmentationModel

MOBILE_REV = '34bbbfdface3c18e5221aa7de6032d7220c6c6a1'


class NativeMobileSAM(SegmentationModel):
    """Run the pinned upstream TinyViT model, one prediction per box, in input order."""

    def __init__(self, cfg, checkout):
        root = Path(checkout).resolve()
        git = ['git', '-C', str(root)]
        if (subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip() != MOBILE_REV
                or subprocess.check_output(git + ['status', '--porcelain', '--', 'mobile_sam'])):
            raise RuntimeError('Unexpected MobileSAM checkout')
        sys.path.insert(0, str(root))
        try:
            mobile_sam = import_module('mobile_sam')
        finally:
            sys.path.remove(str(root))
        self.torch = import_module('torch')
        if not mobile_sam.__file__ or Path(mobile_sam.__file__).resolve().parent != root / 'mobile_sam':
            raise RuntimeError('Unexpected MobileSAM import path')
        self.cfg = cfg
        model = mobile_sam.sam_model_registry['vit_t'](checkpoint=cfg.model_path).to(cfg.device).eval()
        self.predictor = mobile_sam.SamPredictor(model)
        if model.image_encoder.img_size != cfg.imgsz:
            raise ValueError('MobileSAM encoder size differs from recorded configuration')

    def segment(self, rgb, boxes_xyxy):
        torch = self.torch
        boxes = list(boxes_xyxy)
        if not boxes:
            return []
        if len(boxes) > self.cfg.max_boxes:
            raise ValueError('Too many MobileSAM prompts')
        with torch.inference_mode():
            self.predictor.set_image(np.ascontiguousarray(rgb), image_format='RGB')
            coords = torch.as_tensor(boxes, dtype=torch.float32, device=self.cfg.device)
            prompts = self.predictor.transform.apply_boxes_torch(coords, rgb.shape[:2])
            masks, _, _ = self.predictor.predict_torch(None, None, boxes=prompts, multimask_output=False)
            if masks.shape != (len(boxes), 1, *rgb.shape[:2]) or masks.dtype != torch.bool:
                raise RuntimeError('Unexpected MobileSAM output')
            return list(masks[:, 0].cpu().numpy())
