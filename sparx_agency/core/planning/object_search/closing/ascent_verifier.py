"""Single-image substitute for ASCENT's BLIP-2 cosine; no model, transport or server of its own."""
from __future__ import annotations

import math

import cv2
import numpy as np

from sparx_agency.core.common.math.bbox import clip_xyxy
from sparx_agency.core.mapping.detection.ascent_vocabulary import GOALS
from sparx_agency.core.planning.object_search.frontier_views.scoring import WIRE_CODEC, frontier_probability, marked_view
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError


MATCH_THRESHOLD = 0.15
SYSTEM = ('Left: the candidate crop. Right: its red box in the original room for context. '
          'Score whether the candidate itself is the requested object; ignore other objects in the scene. '
          'Use zero if absent. Return only JSON: {"probability": <number from 0 to 1>}.')


def candidate_view(rgb, bbox, mask=None):
    """Emphasize this mask, with an unmodified scene for context. O(pixels)."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = clip_xyxy(bbox, w, h)
    region = np.s_[math.floor(y0):math.ceil(y1), math.floor(x0):math.ceil(x1)]
    crop = rgb[region]
    if not crop.size:
        raise ValueError("empty verification crop")
    if mask is not None:
        if mask.shape != (h, w) or not mask[region].any():
            raise ValueError("candidate mask does not support its crop")
        crop = np.where(mask[region][..., None], crop, crop // 4)
    panels = []
    for image in (crop, marked_view(rgb, bbox)):
        ih, iw = image.shape[:2]
        scale = min(320 / iw, 240 / ih)
        width, height = max(1, round(iw * scale)), max(1, round(ih * scale))
        panel = np.zeros((240, 320, 3), dtype=np.uint8)
        x, y = (320 - width) // 2, (240 - height) // 2
        panel[y:y+height, x:x+width] = cv2.resize(image, (width, height))
        panels.append(panel)
    return WIRE_CODEC.encode(np.concatenate(panels, axis=1))


class AscentVerifier:
    def __init__(self, client, category):
        self.client = client
        self.prompt = "Seems like there is a %s ahead." % GOALS[category].replace("|", "/")
        self.calls = self.errors = 0

    def score_view(self, view_jpeg):
        self.calls += 1
        try:
            reply = self.client.chat_json(SYSTEM, self.prompt, image_jpeg=view_jpeg)
            return frontier_probability(reply)  # same validated JSON type as the shared answer store
        except ObjNavInternalError:
            raise  # model identity drift invalidates a benchmark run
        except (ValueError, RuntimeError, OSError):
            self.errors += 1
            return None
