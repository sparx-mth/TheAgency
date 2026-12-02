"""One visual question about one frontier, not about the room or the camera heading."""
from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import cv2
import numpy as np

from sparx_agency.core.common.math.bbox import BBox, clip_xyxy
from sparx_agency.core.planning.object_search.frame_log.codec import FrameCodec
from sparx_agency.core.planning.object_search.interfaces import VisualReasoner

PROMPT_VERSION = "boxed-frontier-v2"
CONTEXT_PROMPT_VERSION = "boxed-frontier-context-v3"
PROMPT_VERSIONS = (PROMPT_VERSION, CONTEXT_PROMPT_VERSION)
SYSTEM = ('The pictures show the same boundary of explored floor in an indoor object search. '
          'Each red box marks that boundary, not an object detection. Use the visible surroundings to '
          'estimate the chance of finding the requested object by exploring beyond that boundary. '
          'RGB can see farther than depth: consider distant objects and visible space on the bearing '
          'through the box, not evidence behind a different opening. The box is not a distance to an object. '
          'Return only JSON: {"probability": <number between 0 and 1>}.')
SYSTEM_CONTEXT = (
    'The pictures show the same boundary of explored floor in an indoor object search. '
    'Each red box marks that boundary, not an object detection. RGB can see farther than depth: '
    'judge the room or area visible on the bearing through the box, not behind other openings. '
    'First name the space beyond the box and a short visual cue, then score 0 to 100 using anchors: '
    '0-15 dead-end/wall/unlikely room, 20-35 weak generic hallway, 40-60 neutral/unclear opening, '
    '65-85 plausible room or strong cues, 90-100 target visible or direct room match. '
    'Return only JSON: {"space": "<short area>", "cues": "<short phrase>", "score": <integer 0 to 100>}.'
)
MAX_VIEW_SIDE = 640
WIRE_CODEC = FrameCodec(jpeg_quality=85)


def marked_view(rgb: np.ndarray, window: BBox) -> np.ndarray:
    """Draw the projected window in source pixels before scaling. Never mark the source frame."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = clip_xyxy(window, w - 1, h - 1)
    marked = rgb.copy()
    cv2.rectangle(marked, (math.floor(x0), math.floor(y0)), (math.ceil(x1), math.ceil(y1)),
                  (255, 0, 0), max(2, math.ceil(max(h, w) / 250)))
    if max(h, w) > MAX_VIEW_SIDE:
        scale = MAX_VIEW_SIDE / max(h, w)
        marked = cv2.resize(marked, (max(1, round(w * scale)), max(1, round(h * scale))),
                            interpolation=cv2.INTER_AREA)
    return marked


def ask_frontier_details(client: VisualReasoner, target: str, marked: Sequence[np.ndarray], *,
                         depth_limit_m=None, prompt_version: str = PROMPT_VERSION) -> Tuple[float, Dict[str, str]]:
    """One to three same-camera views in one JPEG; returns ``(probability, details)``."""
    if prompt_version not in PROMPT_VERSIONS:
        raise ValueError("unknown frontier prompt_version %r; expected one of %s" % (prompt_version, PROMPT_VERSIONS))
    if not 1 <= len(marked) <= 3:
        raise ValueError("a frontier request needs one to three marked views")
    sheet = marked[0] if len(marked) == 1 else np.concatenate(marked, axis=1)
    query = "Target object: %s" % target
    if depth_limit_m is not None and math.isfinite(depth_limit_m):
        query += "\nMetric depth ends at %g m; the pictures are not clipped there." % depth_limit_m
    system = SYSTEM_CONTEXT if prompt_version == CONTEXT_PROMPT_VERSION else SYSTEM
    reply = client.chat_json(system, query, image_jpeg=WIRE_CODEC.encode(sheet))
    probability = frontier_probability(reply, prompt_version=prompt_version)
    details: Dict[str, str] = {}
    if prompt_version == CONTEXT_PROMPT_VERSION:
        details["space"] = reply["space"].strip()
        cues = reply.get("cues")
        if isinstance(cues, str) and cues.strip():
            details["cues"] = cues.strip()
    return probability, details


def ask_frontier(client: VisualReasoner, target: str, marked: Sequence[np.ndarray], *,
                 depth_limit_m=None, prompt_version: str = PROMPT_VERSION) -> float:
    """One to three same-camera views in one JPEG; works even with single-image model servers."""
    probability, _ = ask_frontier_details(
        client, target, marked, depth_limit_m=depth_limit_m, prompt_version=prompt_version)
    return probability


def frontier_probability(reply, *, prompt_version: str = PROMPT_VERSION) -> float:
    """Validate the model's answer before using or caching it."""
    if prompt_version not in PROMPT_VERSIONS:
        raise ValueError("unknown frontier prompt_version %r" % (prompt_version,))
    if prompt_version == CONTEXT_PROMPT_VERSION:
        if not isinstance(reply, dict):
            raise ValueError("frontier VLM must return a JSON object, got %r" % (reply,))
        space = reply.get("space")
        if not isinstance(space, str) or not space.strip():
            raise ValueError("frontier VLM context reply must name a non-empty space, got %r" % (reply,))
        score = reply.get("score")
        if type(score) is not int or not 0 <= score <= 100:
            raise ValueError("frontier VLM context reply must return an integer score in [0, 100], got %r" % (reply,))
        return float(score) / 100.0
    value = reply.get("probability") if isinstance(reply, dict) else None
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("frontier VLM must return a numeric probability in [0, 1], got %r" % (reply,))
    return float(value)
