"""Closed-set COCO D-FINE detector (ROS-free, local safetensors only).

Heavy dependencies stay inside ``_ensure_model`` so ``core`` remains Python-3.8
importable without torch or transformers.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from sparx_agency.core.common.types.perception import Detection2D
from sparx_agency.core.mapping.detection.snapshots import snapshot_files
from sparx_agency.core.mapping.interfaces.detection_model import DetectionModel

_VALID_DTYPES = ("float32", "float16", "bfloat16")

# Exact 80 COCO labels emitted by HuggingFace D-FINE obj2coco checkpoints.
DFINE_COCO_LABELS = frozenset((
    "aeroplane", "apple", "backpack", "banana", "baseball bat",
    "baseball glove", "bear", "bed", "bench", "bicycle", "bird", "boat",
    "book", "bottle", "bowl", "broccoli", "bus", "cake", "car", "carrot",
    "cat", "cell phone", "chair", "clock", "cow", "cup", "diningtable",
    "dog", "donut", "elephant", "fire hydrant", "fork", "frisbee", "giraffe",
    "hair drier", "handbag", "horse", "hot dog", "keyboard", "kite", "knife",
    "laptop", "microwave", "motorbike", "mouse", "orange", "oven",
    "parking meter", "person", "pizza", "pottedplant", "refrigerator",
    "remote", "sandwich", "scissors", "sheep", "sink", "skateboard", "skis",
    "snowboard", "sofa", "spoon", "sports ball", "stop sign", "suitcase",
    "surfboard", "teddy bear", "tennis racket", "tie", "toaster", "toilet",
    "toothbrush", "traffic light", "train", "truck", "tvmonitor", "umbrella",
    "vase", "wine glass", "zebra",
))

# Normalized prompt text -> canonical D-FINE COCO label.
COCO_PROMPT_ALIASES: Dict[str, str] = {
    "airplane": "aeroplane",
    "cellphone": "cell phone",
    "couch": "sofa",
    "dining table": "diningtable",
    "diningtable": "diningtable",
    "fridge": "refrigerator",
    "hair dryer": "hair drier",
    "houseplant": "pottedplant",
    "monitor": "tvmonitor",
    "motorcycle": "motorbike",
    "plant": "pottedplant",
    "potted plant": "pottedplant",
    "pottedplant": "pottedplant",
    "table": "diningtable",
    "television": "tvmonitor",
    "tv": "tvmonitor",
    "tv monitor": "tvmonitor",
    "tvmonitor": "tvmonitor",
}


def normalize_prompt_key(prompt: str) -> str:
    """Lowercase, collapse whitespace and underscores for alias lookup."""
    return " ".join(str(prompt).strip().lower().replace("_", " ").split())


def coco_label_for_prompt(prompt: str) -> Optional[str]:
    """Return the D-FINE COCO label for ``prompt``, or ``None`` if non-COCO."""
    key = normalize_prompt_key(prompt)
    if not key:
        return None
    if key in DFINE_COCO_LABELS:
        return key
    if key in COCO_PROMPT_ALIASES:
        return COCO_PROMPT_ALIASES[key]
    compact = key.replace(" ", "")
    if compact in DFINE_COCO_LABELS:
        return compact
    return None


@dataclass(frozen=True)
class DFineConfig:
    """Validated configuration for a local HuggingFace D-FINE checkpoint."""

    model_path: str = "models/detector_eval/dfine-large-obj2coco-e25"
    device: str = "cuda:0"
    conf_thresh: float = 0.45
    max_det: int = 100
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if not self.model_path or not self.model_path.strip():
            raise ValueError("DFineConfig.model_path must be non-empty")
        if not math.isfinite(self.conf_thresh) or not (0.0 <= self.conf_thresh <= 1.0):
            raise ValueError("conf_thresh must be in [0, 1], got %r" % (self.conf_thresh,))
        if self.max_det < 1:
            raise ValueError("max_det must be >= 1, got %d" % self.max_det)
        if self.dtype not in _VALID_DTYPES:
            raise ValueError("dtype must be one of %s, got %r" % (_VALID_DTYPES, self.dtype))


class DFineDetector(DetectionModel):
    """Closed-set D-FINE COCO detector implementing :class:`DetectionModel`."""

    def __init__(self, config: Optional[DFineConfig] = None) -> None:
        self._cfg = config or DFineConfig()
        self._prompts: List[str] = []
        self._coco_to_prompt: Dict[str, str] = {}
        self._model = None
        self._processor = None

    @property
    def cfg(self) -> DFineConfig:
        return self._cfg

    @property
    def prompts(self) -> List[str]:
        return list(self._prompts)

    @property
    def coco_to_prompt(self) -> Dict[str, str]:
        return dict(self._coco_to_prompt)

    def set_prompts(self, prompts: Sequence[str]) -> None:
        cleaned = [str(p).strip() for p in prompts if str(p).strip()]
        if not cleaned:
            raise ValueError("set_prompts requires at least one non-empty prompt")
        mapping: Dict[str, str] = {}
        for prompt in cleaned:
            coco = coco_label_for_prompt(prompt)
            # First matching caller prompt wins so aliases never double-emit.
            if coco is not None and coco not in mapping:
                mapping[coco] = prompt
        self._prompts = cleaned
        self._coco_to_prompt = mapping

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        path = Path(self._cfg.model_path).expanduser()
        snapshot_files(path)
        import torch
        from transformers import AutoConfig, AutoImageProcessor, DFineForObjectDetection

        config = AutoConfig.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        if getattr(config, "model_type", None) not in ("d_fine", "dfine"):
            raise ValueError("Expected a D-FINE snapshot, got %r" % (getattr(config, "model_type", None),))
        processor = AutoImageProcessor.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False)
        model, info = DFineForObjectDetection.from_pretrained(
            str(path), config=config, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, dtype=getattr(torch, self._cfg.dtype),
            output_loading_info=True)
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError("D-FINE checkpoint did not load cleanly: %s" % info)
        model.eval().to(self._cfg.device)
        self._model, self._processor = model, processor
        return model

    def warmup(self) -> None:
        self._ensure_model()
        if self._coco_to_prompt:
            self.detect(np.zeros((64, 64, 3), dtype=np.uint8))

    def detect(self, rgb: np.ndarray) -> List[Detection2D]:
        if not self._prompts:
            raise RuntimeError("set_prompts() must be called before detect()")
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected HxWx3 RGB array, got shape %s" % (rgb.shape,))
        if not self._coco_to_prompt:
            return []
        frame = np.ascontiguousarray(rgb if rgb.dtype == np.uint8 else np.clip(rgb * 255.0, 0, 255).astype(np.uint8))
        h, w = int(frame.shape[0]), int(frame.shape[1])
        model = self._ensure_model()
        import torch
        from PIL import Image

        inputs = self._processor(images=Image.fromarray(frame), return_tensors="pt")
        dtype = getattr(torch, self._cfg.dtype)
        inputs = {
            k: v.to(device=self._cfg.device, dtype=dtype if v.is_floating_point() else None)
            for k, v in inputs.items()
        }
        with torch.no_grad():
            outputs = model(**inputs)
        target_sizes = torch.tensor([[h, w]], device=self._cfg.device)
        raw = self._processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=self._cfg.conf_thresh)[0]
        return self._decode_detections(raw, model.config.id2label, w, h)

    def _decode_detections(self, raw, id2label, w: int, h: int) -> List[Detection2D]:
        scores = raw["scores"].detach().float().cpu().tolist()
        labels = raw["labels"].detach().cpu().tolist()
        boxes = raw["boxes"].detach().float().cpu().tolist()
        dets: List[Detection2D] = []
        for score, label_id, box in zip(scores, labels, boxes):
            coco_name = id2label.get(int(label_id), id2label.get(str(int(label_id))))
            if coco_name is None:
                continue
            prompt = self._coco_to_prompt.get(str(coco_name).strip().lower())
            if prompt is None:
                continue
            x1, y1, x2, y2 = self._clamp_box(box, w, h)
            if x2 <= x1 or y2 <= y1:
                continue
            dets.append(Detection2D(
                label=prompt, score=float(score),
                bbox_xyxy=(x1, y1, x2, y2), frame_w=w, frame_h=h))
        dets.sort(key=lambda d: d.score, reverse=True)
        return dets[: self._cfg.max_det]

    @staticmethod
    def _clamp_box(box: Sequence[float], w: int, h: int) -> Tuple[int, int, int, int]:
        x1 = max(0, min(w, int(round(box[0]))))
        y1 = max(0, min(h, int(round(box[1]))))
        x2 = max(0, min(w, int(round(box[2]))))
        y2 = max(0, min(h, int(round(box[3]))))
        return x1, y1, x2, y2

    def preprocessing(self) -> Dict[str, object]:
        return {
            "input": "RGB uint8 HWC -> PIL -> HF DFineImageProcessor",
            "boxes": "original pixels XYXY, integer",
            "closed_set": "COCO-80 (D-FINE)",
            "active_coco_map": dict(self._coco_to_prompt),
        }
