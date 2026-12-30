"""OWLv2 open-vocabulary detector, queried and decoded the way PIGEON does (ROS-free, local safetensors only).

A :class:`~sparx_agency.core.mapping.interfaces.detection_model.DetectionModel`
that reproduces ``pigeon/models/owlv2.py`` and the OWLv2 branch of
``pigeon/eval/gpu_manager.py`` (``pechpo/pigeon`` at ``4640ab7``, MIT):

* ``google/owlv2-base-patch16-ensemble`` in half precision;
* the text queries are the class strings as given -- no prompt template, no
  normalisation -- encoded once per query list and cached;
* the frame is preprocessed to 480 x 640 as transformers 4.49 did it
  (``owlv2_preprocess``) and embedded with interpolated position encodings;
* every image patch proposes one box; it carries its best-scoring query's
  label and that query's sigmoid score, and is kept when the score is
  strictly above the threshold (upstream 0.20). There is no NMS;
* boxes are scaled by the frame's longer side (the model saw a padded
  square), divided by the frame size and clipped to ``[0, 1]``.

Because a box takes its best query's label, a second query changes which
boxes the first one keeps: this is what the ``staircases`` co-query of
:class:`~sparx_agency.core.mapping.detection.pigeon.PigeonDetector` relies on.

Upstream pins transformers 4.49. The preprocessing, the text encoding and the
decoding here do not depend on the installed release (both 4.49 and 5.x are
handled); the model's own forward pass is that release's.

``torch`` and ``transformers`` are imported lazily, on first use.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from sparx_agency.core.common.types.perception import Detection2D
from sparx_agency.core.mapping.detection.normalized_detection import (
    NormalizedDetection, normalized, to_detection2d)
from sparx_agency.core.mapping.detection.owlv2_preprocess import PAD_VALUE, owlv2_pixel_values
from sparx_agency.core.mapping.detection.snapshots import snapshot_files
from sparx_agency.core.mapping.interfaces.detection_model import DetectionModel

_VALID_DTYPES = ("float16", "float32")


@dataclass(frozen=True)
class Owlv2Config:
    """Configuration of :class:`Owlv2Detector`; the defaults are PIGEON's.

    Attributes:
        model_path: Local Hugging Face snapshot of
            ``google/owlv2-base-patch16-ensemble`` (``model.safetensors``).
        device: Torch device string; no fallback to another device.
        conf_thresh: A box is kept when its score is strictly above this
            (upstream 0.20 per frame).
        input_height: Model input height (upstream 480).
        input_width: Model input width (upstream 640).
        dtype: ``float16`` as upstream; ``float32`` is required on CPU.
    """

    model_path: str = "models/objnav/owlv2-base-patch16-ensemble"
    device: str = "cuda:0"
    conf_thresh: float = 0.20
    input_height: int = 480
    input_width: int = 640
    dtype: str = "float16"

    def __post_init__(self) -> None:
        for name in ("model_path", "device"):
            if not str(getattr(self, name)).strip():
                raise ValueError("Owlv2Config.%s must be set" % name)
        if (isinstance(self.conf_thresh, bool) or not math.isfinite(self.conf_thresh)
                or not 0.0 <= self.conf_thresh <= 1.0):
            raise ValueError("conf_thresh must be in [0, 1], got %r" % (self.conf_thresh,))
        for name in ("input_height", "input_width"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError("%s must be a positive integer" % name)
        if self.dtype not in _VALID_DTYPES:
            raise ValueError("dtype must be one of %s, got %r" % (_VALID_DTYPES, self.dtype))
        if self.device == "cpu" and self.dtype != "float32":
            raise ValueError("CPU OWLv2 requires float32; no implicit dtype fallback")


class Owlv2Detector(DetectionModel):
    """PIGEON's OWLv2 wrapper behind the shared detector interface; the prompts are the text queries, verbatim."""

    def __init__(self, config: Optional[Owlv2Config] = None) -> None:
        self.cfg = config or Owlv2Config()
        self._prompts: List[str] = []
        self._runtime = None
        self._text_cache: Dict[Tuple[str, ...], SimpleNamespace] = {}

    @property
    def prompts(self) -> List[str]:
        return list(self._prompts)

    def set_prompts(self, prompts: Sequence[str]) -> None:
        cleaned = [str(p) for p in prompts if str(p).strip()]
        if not cleaned:
            raise ValueError("set_prompts requires at least one non-empty prompt")
        self._prompts = cleaned

    def warmup(self) -> None:
        self._ensure_model()
        if self._prompts:
            self.predict(np.zeros((480, 640, 3), dtype=np.uint8))

    def detect(self, rgb: np.ndarray) -> List[Detection2D]:
        """The kept boxes with upstream's pixel boxes, in the model's patch order."""
        height, width = np.asarray(rgb).shape[:2]
        boxes = (to_detection2d(detection, width, height) for detection in self.predict(rgb))
        return [box for box in boxes if box is not None]

    def predict(self, rgb: np.ndarray, queries: Optional[Sequence[str]] = None,
                threshold: Optional[float] = None) -> List[NormalizedDetection]:
        """Upstream's ``OWLv2.predict``: boxes as clipped fractions of the frame, in the model's patch order.

        Args:
            rgb: ``HxWx3`` uint8 RGB frame.
            queries: Text queries for this call alone; the prompts set by
                :meth:`set_prompts` when None. Upstream's pre-STOP check asks
                for the target alone (``eval/gpu_manager.py`` lines 234-237).
            threshold: Score a box must exceed for this call alone;
                ``conf_thresh`` when None (the pre-STOP check uses 0.15).
        """
        prompts = self._prompts if queries is None else [str(q) for q in queries if str(q).strip()]
        if not prompts:
            raise RuntimeError("set_prompts() must be called before detect()")
        floor = self.cfg.conf_thresh if threshold is None else float(threshold)
        if not 0.0 <= floor <= 1.0:
            raise ValueError("threshold must be in [0, 1], got %r" % (threshold,))
        runtime = self._ensure_model()
        torch, model, cfg = runtime.torch, runtime.model, self.cfg
        queries = tuple(prompts)
        text = self._text_state(queries)
        height, width = np.asarray(rgb).shape[:2]
        pixel_values = torch.from_numpy(owlv2_pixel_values(
            rgb, cfg.input_height, cfg.input_width, runtime.mean, runtime.std, runtime.rescale_factor)).to(cfg.device)
        with torch.inference_mode():
            feature_map, _ = model.image_embedder(pixel_values=pixel_values, interpolate_pos_encoding=True)
            batch, rows, cols, hidden = feature_map.shape
            image_feats = feature_map.reshape(batch, rows * cols, hidden)
            count = text.input_ids.shape[0] // batch
            query_embeds = text.embeds.reshape(batch, count, -1)
            query_mask = text.input_ids.reshape(batch, count, -1)[..., 0] > 0
            logits, _ = model.class_predictor(image_feats=image_feats, query_embeds=query_embeds,
                                              query_mask=query_mask)
            centre_boxes = model.box_predictor(image_feats, feature_map, interpolate_pos_encoding=True)
            # The image processor's ``post_process_object_detection`` (identical in 4.49 and 5.x), written out.
            best = torch.max(logits, dim=-1)
            scores, labels = torch.sigmoid(best.values)[0], best.indices[0]
            cx, cy, w, h = centre_boxes.unbind(-1)
            corners = torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)
            longer = torch.tensor([[max(height, width)] * 4], device=corners.device).unsqueeze(1)
            pixels = (corners * longer)[0]                    # of the padded square the model saw
            keep = scores > floor
            frame = torch.tensor([width, height, width, height], device=pixels.device)
            fractions = (pixels[keep].to(torch.float32) / frame).cpu().numpy()
            kept_scores = scores[keep].to(torch.float32).cpu().numpy().tolist()
            kept_labels = labels[keep].cpu().tolist()
        boxes = np.clip(fractions, 0.0, 1.0).tolist()
        return [normalized(queries[label], score, box) for box, score, label in zip(boxes, kept_scores, kept_labels)]

    def preprocessing(self) -> Dict[str, object]:
        return {"input": "RGB uint8 HWC -> [0, 1] -> gray (%.1f) pad to square -> %dx%d anti-aliased linear resize "
                         "-> checkpoint mean/std (transformers 4.49's Owlv2ImageProcessor, written out)"
                         % (PAD_VALUE, self.cfg.input_height, self.cfg.input_width),
                "queries": "class strings verbatim, one multi-query pass, text embeddings cached",
                "score": "sigmoid of each patch's best query; strictly above %.2f; no NMS" % self.cfg.conf_thresh,
                "boxes": "fractions of the frame, clipped to [0, 1]",
                "position_encoding": "interpolated", "model_forward": "installed transformers release"}

    # -- loading and text ----------------------------------------------------------------------------------------
    def _text_state(self, queries: Tuple[str, ...]) -> SimpleNamespace:
        cached = self._text_cache.get(queries)
        if cached is not None:
            return cached
        runtime = self._ensure_model()
        torch = runtime.torch
        tokens = runtime.tokenizer(list(queries), padding="max_length", return_tensors="pt")
        input_ids = tokens["input_ids"].to(self.cfg.device)
        attention_mask = tokens["attention_mask"].to(self.cfg.device)
        with torch.inference_mode():
            features = runtime.model.owlv2.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
            if not torch.is_tensor(features):                # transformers >= 5 returns the output object
                features = features.pooler_output
            embeds = features / torch.linalg.norm(features, dim=-1, keepdim=True)
        state = SimpleNamespace(input_ids=input_ids, attention_mask=attention_mask, embeds=embeds)
        self._text_cache[queries] = state
        return state

    def _ensure_model(self):
        if self._runtime is not None:
            return self._runtime
        path = Path(self.cfg.model_path).expanduser()
        snapshot_files(path)
        try:
            import torch
            from transformers import AutoConfig, AutoTokenizer, Owlv2ForObjectDetection
        except ImportError as exc:
            raise ImportError("OWLv2 needs the separate detector environment; see serve/README.md") from exc
        if self.cfg.device != "cpu" and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA is unavailable; no CPU fallback")
        config = AutoConfig.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        if getattr(config, "model_type", None) != "owlv2":
            raise ValueError("Expected an OWLv2 snapshot, got %r" % (getattr(config, "model_type", None),))
        processing = json.loads((path / "preprocessor_config.json").read_text())
        if not all(processing.get(key, True) for key in ("do_rescale", "do_pad", "do_resize", "do_normalize")):
            raise ValueError("This OWLv2 snapshot disables a preprocessing step upstream relies on")
        tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        model, info = Owlv2ForObjectDetection.from_pretrained(
            str(path), config=config, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            output_loading_info=True)
        if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError("OWLv2 checkpoint did not load cleanly: %s" % info)
        model.eval().to(device=self.cfg.device, dtype=getattr(torch, self.cfg.dtype))
        self._runtime = SimpleNamespace(
            torch=torch, model=model, tokenizer=tokenizer, mean=tuple(processing["image_mean"]),
            std=tuple(processing["image_std"]), rescale_factor=float(processing["rescale_factor"]))
        return self._runtime
