"""BLIP-2 ITC frontier scoring against a native ASCENT model host, without its detectors.

Under ``--perception ground-truth`` the detector and segmenter are the
simulator's, so the native ASCENT pipeline is not built. ``--frontier-scorer
blip2`` keeps the frontier valuation of the ASCENT preset all the same: the
same ``/frontier_itc`` route, caption and JPEG wire format as
:meth:`~...mp3d.ascent_native.pipeline.NativePipeline.score_frontier`, so a GT
run isolates perception and leaves the frontier scorer unchanged.
"""
from __future__ import annotations

import base64

import numpy as np
import requests

from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.llm import public_service_url

#: The ASCENT preset's frontier model and caption (``ascent_native/pipeline.py``), kept literal so this
#: client loads without the pinned ASCENT checkout.
FRONTIER_MODEL = 'blip2_image_text_matching/pretrain'
FRONTIER_PROMPT = 'Seems like there is a {} ahead.'
FRONTIER_PROMPT_VERSION = 'boxed-blip2-itc-v1'
JPEG_QUALITY = 90
#: Hosts built before ``/frontier_itc`` existed serve the identical BLIP-2 ITC handler as ``/blip2itm``.
LEGACY_ROUTE = '/blip2itm'


def encode_image(image: np.ndarray) -> str:
    """ASCENT's ``model_api.server_wrapper_out.image_to_str``: OpenCV JPEG at quality 90, base64."""
    import cv2
    ok, buffer = cv2.imencode('.jpg', image, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise ValueError('Could not JPEG-encode the frontier sheet')
    return base64.b64encode(buffer).decode('utf-8')


class Blip2FrontierClient:
    """The frontier VLM role served by BLIP-2 ITC: one clipped cosine similarity per marked sheet.

    Args:
        url: The native ASCENT model host (``ascent_native/serve.py``).
        timeout_s: Bounded HTTP timeout per request.
    """

    def __init__(self, url: str, timeout_s: float = 30.0):
        self.url = public_service_url(url).rstrip('/')
        self.timeout_s = timeout_s
        self.identity = None
        self.route = None
        self.calls = 0

    def health(self) -> dict:
        """The host's BLIP-2 identity (weights and wire); refuses a non-ASCENT host or one whose BLIP-2 changed mid-run.

        The route is read from the host each time and kept out of the identity: a
        restarted host of a newer build serves the same handler under ``/frontier_itc``.
        """
        response = requests.get(self.url + '/health', timeout=self.timeout_s)
        response.raise_for_status()
        data = response.json()
        blip2 = data.get('blip2')
        if not isinstance(blip2, dict) or blip2.get('match_head') != 'itc' or 'weights' not in blip2:
            raise RuntimeError('%s is not a native ASCENT host with BLIP-2 ITC' % self.url)
        self.route = data.get('frontier_route') or LEGACY_ROUTE
        if self.identity is not None and self.identity != blip2:
            raise RuntimeError('The BLIP-2 frontier host changed during the run')
        self.identity = blip2
        return dict(blip2, model=FRONTIER_MODEL)

    def probe(self) -> None:
        """One real request, so an unusable route fails at start-up and not at the first frontier."""
        self.score_frontier('chair', np.zeros((64, 64, 3), np.uint8))
        self.calls = 0

    def score_frontier(self, target: str, sheet: np.ndarray) -> float:
        """The BLIP-2 ITC similarity of ``sheet`` to the ASCENT caption for ``target``, clipped to [0, 1]."""
        payload = dict(image=encode_image(sheet), method='cosine', txt=FRONTIER_PROMPT.format(target))
        if self.route is None:
            self.health()
        response = requests.post(self.url + self.route, json=payload, timeout=self.timeout_s)
        response.raise_for_status()
        score = response.json()['response']
        if type(score) not in (int, float) or not np.isfinite(score):
            raise ValueError('Invalid BLIP-2 frontier similarity')
        self.calls += 1
        return float(np.clip(score, 0., 1.))
