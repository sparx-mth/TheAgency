"""Single-image substitute for ASCENT's BLIP-2 cosine; no model, transport or server of its own."""
from __future__ import annotations

from sparx_agency.core.mapping.detection.ascent_vocabulary import GOALS
from sparx_agency.core.planning.object_search.frontier_views.scoring import WIRE_CODEC, frontier_probability
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError


MATCH_THRESHOLD = 0.15
SYSTEM = ('Score how well the sentence matches what is visibly present in this image. '
          'Use zero if the object is absent. Return only JSON: {"probability": <number from 0 to 1>}.')


class AscentVerifier:
    def __init__(self, client, category):
        self.client = client
        self.prompt = "Seems like there is a %s ahead." % GOALS[category].replace("|", "/")
        self.calls = self.errors = 0
        self.reset()

    def reset(self):
        self.confirmed = False
        self.score = None

    def observe(self, rgb):
        if self.confirmed:
            return
        self.calls += 1
        try:
            reply = self.client.chat_json(SYSTEM, self.prompt, image_jpeg=WIRE_CODEC.encode(rgb))
            self.score = frontier_probability(reply)  # same validated JSON type as the shared answer store
        except ObjNavInternalError:
            raise  # model identity drift invalidates a benchmark run
        except (ValueError, RuntimeError, OSError):
            self.errors += 1
            self.score = None
            return
        self.confirmed = self.score >= MATCH_THRESHOLD
