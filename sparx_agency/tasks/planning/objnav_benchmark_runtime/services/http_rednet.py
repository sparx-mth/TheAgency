"""Pin locally approved RedNet identity, independently of the echoed frame receipt."""
from __future__ import annotations

import math
import re

import numpy as np
import requests

from sparx_agency.core.planning.objnav.errors import ObjNavInternalError
from sparx_agency.tasks.mapping.scene_graph.serve import rednet_contract as wire
from sparx_agency.tasks.mapping.scene_graph.serve.provision_rednet import FILENAME, read_receipt


class HttpRedNet:
    def __init__(self, url, receipt, timeout_s=30., *, scene=None, device="cpu"):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("positive finite RedNet timeout required")
        if not re.fullmatch(r"cpu|cuda:[0-9]+", device):
            raise ValueError("explicit RedNet device required")
        self.url, self.timeout_s = url.rstrip("/"), timeout_s
        self.expected = wire.metadata(read_receipt(receipt), scene)
        self.device = device
        self.session = requests.Session()
        self.identity = self.last_receipt = None

    def health(self):
        response = self.session.get(self.url + "/health", timeout=self.timeout_s)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict) or data.get("ok") is not True:
            raise ObjNavInternalError("unhealthy RedNet service")
        meta = data.get("metadata")
        if (data.get("model") != FILENAME or data.get("device") != self.device or not isinstance(meta, dict)
                or any(k not in meta or meta[k] != v for k, v in self.expected.items())):
            raise ObjNavInternalError("RedNet identity does not match the approved receipt and service options")
        identity = {k: data[k] for k in ("model", "device", "metadata")}
        if self.identity is not None and self.identity != identity:
            raise ObjNavInternalError("RedNet identity changed")
        self.identity = identity
        return identity

    def probe(self):
        identity = self.health()
        rgb, depth = np.zeros((480, 640, 3), np.uint8), np.ones((480, 640), np.float32)
        self.stairs(0, rgb, depth)
        if self.expected["scene"] is not None:
            self.classify_scene(0, rgb, depth)
        self.last_receipt = None
        return identity

    def stairs(self, step, rgb, depth):
        return self._request("/stairs", step, rgb, depth)

    def classify_scene(self, step, rgb, depth):
        if self.expected["scene"] is None:
            raise ObjNavInternalError("Places365 was not enabled")
        return self._request("/scene", step, rgb, depth)

    def _request(self, path, step, rgb, depth):
        self.last_receipt = None
        if self.identity is None:
            raise ObjNavInternalError("RedNet must be pinned before inference")
        try:
            body = wire.request(step, rgb, depth)
            response = self.session.post(self.url + path, json=body, timeout=self.timeout_s)
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("expected RedNet response object")
            if any(data.get(k) != v for k, v in self.identity.items()):
                raise ObjNavInternalError("RedNet model/config changed during inference")
            result = wire.answer(data, body, scene=path == "/scene")
            self.last_receipt = {key: data[key] for key in (*wire.ECHO, "ms", "peak_rss_mib")}
            return result
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            raise ObjNavInternalError("RedNet frame failed") from exc
