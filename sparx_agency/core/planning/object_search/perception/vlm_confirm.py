"""Contrastive room-and-class VLM verification for candidate target detections.

Replaces yes/no box prompts (which suffer from VLM yes-bias on noisy crops) with a
forced-choice question over the target, its top confusable classes, and "other", paired
with global room context. Python 3.8 compatible, pure numpy/cv2, zero torch/scipy.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from sparx_agency.core.common.label_match import normalize_label
from sparx_agency.core.common.math.bbox import BBox, clip_xyxy
from sparx_agency.core.planning.object_search.frame_log.codec import FrameCodec
from sparx_agency.core.planning.object_search.interfaces import VisualReasoner

OTHER_OPTION = "other"
CONFIRM_PROMPT_VERSION = "contrastive-room-confirm-v1"
WIRE_CODEC = FrameCodec(jpeg_quality=85)

# Top confusable indoor distractors per ObjectNav category (HM3D + MP3D).
CONFUSABLE_CLASSES: Dict[str, Tuple[str, ...]] = {
    "bed": ("sofa", "counter", "table", "chair"),
    "cabinet": ("door", "counter", "chest of drawers", "wall"),
    "chair": ("stool", "sofa", "table", "cabinet"),
    "chest of drawers": ("cabinet", "table", "counter", "bed"),
    "clothes": ("towel", "cushion", "curtain", "bed"),
    "counter": ("table", "cabinet", "sink", "bed"),
    "cushion": ("towel", "clothes", "sofa", "chair"),
    "fireplace": ("cabinet", "tv monitor", "picture", "door"),
    "gym equipment": ("chair", "table", "stool", "cabinet"),
    "picture": ("tv monitor", "window", "mirror", "door"),
    "plant": ("chair", "lamp", "cabinet", "table"),
    "seating": ("chair", "sofa", "stool", "bed"),
    "shower": ("bathtub", "door", "window", "cabinet"),
    "sink": ("counter", "toilet", "bathtub", "cabinet"),
    "sofa": ("bed", "chair", "cushion", "table"),
    "stool": ("chair", "table", "toilet", "cabinet"),
    "table": ("counter", "chair", "cabinet", "bed"),
    "toilet": ("sink", "chair", "stool", "bathtub"),
    "towel": ("clothes", "cushion", "curtain", "bed"),
    "tv monitor": ("picture", "window", "mirror", "cabinet"),
    "bathtub": ("shower", "sink", "bed", "counter"),
}
_DEFAULT_DISTRACTORS = ("chair", "table", "cabinet", "wall or door")

SYSTEM_CONFIRM = (
    "You are verifying an indoor robot's object detection. The left panel shows the full camera view "
    "with the candidate boxed in red (for room context); if a right panel is shown, it is a zoomed crop "
    "of the same red box. First identify the room, then choose which single option best matches the "
    "boxed object (pick 'other' if it is background, a wall, a doorway, or none of the named objects). "
    'Return only JSON: {"room": "<short room name>", "choice": "<exact option>", "confidence": <integer 0 to 100>}.'
)


@dataclass(frozen=True)
class VlmConfirmConfig:
    """Thresholds and image-panel geometry for contrastive VLM confirmation."""

    min_confidence: float = 0.60
    pad_ratio: float = 0.35
    max_side: int = 640
    include_crop_panel: bool = True
    max_distractors: int = 4

    def __post_init__(self) -> None:
        if isinstance(self.min_confidence, bool) or not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must lie in [0, 1], got %r" % (self.min_confidence,))
        if isinstance(self.pad_ratio, bool) or not math.isfinite(self.pad_ratio) or self.pad_ratio < 0.0:
            raise ValueError("pad_ratio must be finite and non-negative, got %r" % (self.pad_ratio,))
        if type(self.max_side) is not int or self.max_side < 64:
            raise ValueError("max_side must be an int >= 64, got %r" % (self.max_side,))
        if type(self.max_distractors) is not int or self.max_distractors < 1:
            raise ValueError("max_distractors must be an int >= 1, got %r" % (self.max_distractors,))


@dataclass(frozen=True)
class ConfirmationVerdict:
    """Structured outcome of a contrastive VLM confirmation call."""

    confirmed: bool
    chosen: str
    room: str
    confidence: float
    options: Tuple[str, ...]


def contrastive_options(target: str, distractors: Optional[Sequence[str]] = None,
                        max_distractors: int = 4) -> Tuple[str, ...]:
    """Return deduplicated forced-choice options: target, confusable distractors, and 'other'."""
    clean_target = str(target or "").strip()
    if not clean_target:
        raise ValueError("target label must be a non-empty string")
    norm_target = normalize_label(clean_target)
    pool = distractors if distractors is not None else CONFUSABLE_CLASSES.get(norm_target, _DEFAULT_DISTRACTORS)
    seen = {norm_target, OTHER_OPTION}
    picked = [clean_target]
    for item in pool:
        label = str(item or "").strip()
        norm = normalize_label(label)
        if label and norm not in seen:
            seen.add(norm)
            picked.append(label)
            if len(picked) >= 1 + max_distractors:
                break
    picked.append(OTHER_OPTION)
    return tuple(picked)


def build_confirm_image(rgb: np.ndarray, box_xyxy: BBox, config: Optional[VlmConfirmConfig] = None) -> np.ndarray:
    """Compose an RGB panel with the red-boxed full view and optional zoomed crop; never mutates input."""
    cfg = config or VlmConfirmConfig()
    img = np.asarray(rgb)
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8 or min(img.shape[:2]) == 0:
        raise ValueError("Expected non-empty HxWx3 uint8 RGB")
    h, w = img.shape[:2]
    x0, y0, x1, y1 = clip_xyxy(box_xyxy, w - 1, h - 1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("box_xyxy has zero area inside image: %r" % (box_xyxy,))
    full = img.copy()
    thickness = max(2, math.ceil(max(h, w) / 250))
    cv2.rectangle(full, (math.floor(x0), math.floor(y0)), (math.ceil(x1), math.ceil(y1)), (255, 0, 0), thickness)
    if max(h, w) > cfg.max_side:
        scale = cfg.max_side / float(max(h, w))
        full = cv2.resize(full, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    if not cfg.include_crop_panel:
        return full
    mx, my = cfg.pad_ratio * (x1 - x0), cfg.pad_ratio * (y1 - y0)
    cx0, cy0 = max(0, math.floor(x0 - mx)), max(0, math.floor(y0 - my))
    cx1, cy1 = min(w, math.ceil(x1 + mx)), min(h, math.ceil(y1 + my))
    crop = img[cy0:cy1, cx0:cx1]
    fh = full.shape[0]
    cw = max(1, round(crop.shape[1] * (fh / float(max(1, crop.shape[0])))))
    cw = min(cw, full.shape[1])
    crop_resized = cv2.resize(crop, (cw, fh), interpolation=cv2.INTER_AREA)
    return np.concatenate((full, crop_resized), axis=1)


def validate_confirm_reply_schema(reply) -> Tuple[str, str, int]:
    """Validate the raw JSON structure of a contrastive confirmation reply; return (room, choice, confidence)."""
    if not isinstance(reply, dict):
        raise ValueError("VLM confirm reply must be a JSON object, got %r" % (reply,))
    room = reply.get("room")
    if not isinstance(room, str) or not room.strip():
        raise ValueError("VLM confirm reply must include a non-empty room, got %r" % (reply,))
    raw_choice = reply.get("choice")
    if not isinstance(raw_choice, str) or not raw_choice.strip():
        raise ValueError("VLM confirm reply must include a non-empty choice, got %r" % (reply,))
    raw_conf = reply.get("confidence")
    if type(raw_conf) is not int or not 0 <= raw_conf <= 100:
        raise ValueError("VLM confirm reply must include integer confidence in [0, 100], got %r" % (reply,))
    return room.strip(), raw_choice, raw_conf


def parse_confirm_reply(reply, target: str, options: Sequence[str], min_confidence: float) -> ConfirmationVerdict:
    """Strictly validate the contrastive JSON reply and return a ConfirmationVerdict."""
    room, raw_choice, raw_conf = validate_confirm_reply_schema(reply)
    norm_map = {normalize_label(opt): opt for opt in options}
    norm_choice = normalize_label(raw_choice)
    if norm_choice not in norm_map:
        raise ValueError("VLM confirm choice %r is not one of %r" % (raw_choice, tuple(options)))
    chosen = norm_map[norm_choice]
    conf = float(raw_conf) / 100.0
    confirmed = (norm_choice == normalize_label(target)) and (conf >= min_confidence)
    return ConfirmationVerdict(confirmed=confirmed, chosen=chosen, room=room,
                               confidence=conf, options=tuple(options))


def confirm_target(client: VisualReasoner, rgb: np.ndarray, box_xyxy: BBox, target: str, *,
                   distractors: Optional[Sequence[str]] = None,
                   config: Optional[VlmConfirmConfig] = None) -> ConfirmationVerdict:
    """Ask a VisualReasoner to confirm a candidate box against confusable classes in room context."""
    cfg = config or VlmConfirmConfig()
    options = contrastive_options(target, distractors=distractors, max_distractors=cfg.max_distractors)
    panel = build_confirm_image(rgb, box_xyxy, cfg)
    query = "Candidate detector label: %s\nOptions: %s" % (target, ", ".join(options))
    reply = client.chat_json(SYSTEM_CONFIRM, query, image_jpeg=WIRE_CODEC.encode(panel))
    return parse_confirm_reply(reply, target, options, cfg.min_confidence)
