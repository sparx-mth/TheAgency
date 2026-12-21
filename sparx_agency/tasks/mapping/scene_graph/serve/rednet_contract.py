"""RedNet v1: lossless frame transport and capture-specific response receipts."""
from __future__ import annotations

import base64
import hashlib
import math

import numpy as np

from .provision_rednet import FILENAME, PREPROCESSING, STAIR_CLASS

BACKEND = FILENAME[:-4]
ECHO = ("version", "step", "h", "w", "request_sha256")


def metadata(receipt, scene=None):
    return dict(backend=BACKEND, receipt=receipt, preprocessing=PREPROCESSING, stair_class_id=STAIR_CLASS,
                dtype="float32", input="HWC RGB8 + HW normalized float32 LE", output="HW binary uint8", scene=scene)


def _check_shape(step, h, w):
    if (any(type(x) is not int for x in (step, h, w)) or step < 0 or not 0 < h <= 480 or not 0 < w <= 640):
        raise ValueError("invalid RedNet step or dimensions")


def _digest(step, h, w, rgb, depth):
    digest = hashlib.sha256(("1:%d:%d:%d:" % (step, h, w)).encode("ascii"))
    digest.update(rgb)
    digest.update(depth)
    return digest.hexdigest()


def _encode(data):
    return base64.b64encode(data).decode("ascii")


def _decode(value, length):
    if not isinstance(value, str):
        raise ValueError("expected base64 data")
    raw = base64.b64decode(value, validate=True)
    if len(raw) != length:
        raise ValueError("incorrect RedNet frame byte count")
    return raw


def _check_depth(depth):
    if not np.isfinite(depth).all() or (depth < 0).any() or (depth > 1).any():
        raise ValueError("RedNet depth must be normalized and finite")


def request(step, rgb, depth):
    h, w = depth.shape
    _check_shape(step, h, w)
    if rgb.dtype != np.uint8 or rgb.shape != (h, w, 3) or depth.dtype.kind != "f":
        raise ValueError("unaligned RGB-D or wrong dtype")
    _check_depth(depth)
    color = np.ascontiguousarray(rgb).tobytes()
    optical = np.ascontiguousarray(depth, dtype="<f4").tobytes()
    return dict(version=1, step=step, h=h, w=w, rgb_u8_b64=_encode(color), depth_f32le_b64=_encode(optical),
                request_sha256=_digest(step, h, w, color, optical))


def parse(body):
    if not isinstance(body, dict) or type(body.get("version")) is not int or body["version"] != 1:
        raise ValueError("unknown RedNet contract")
    step, h, w = body.get("step"), body.get("h"), body.get("w")
    _check_shape(step, h, w)
    color = _decode(body.get("rgb_u8_b64"), h * w * 3)
    optical = _decode(body.get("depth_f32le_b64"), h * w * 4)
    if _digest(step, h, w, color, optical) != body.get("request_sha256"):
        raise ValueError("RedNet request digest mismatch")
    depth = np.frombuffer(optical, dtype="<f4").reshape(h, w)
    _check_depth(depth)
    return np.frombuffer(color, np.uint8).reshape(h, w, 3), depth


def encode_mask(mask, shape):
    if mask.shape != shape or not np.all((mask == 0) | (mask == 1)):
        raise ValueError("invalid stair mask")
    return _encode(np.ascontiguousarray(mask, dtype=np.uint8))


def answer(data, body, scene=False):
    if any(type(data.get(k)) is not type(body[k]) or data[k] != body[k] for k in ECHO):
        raise ValueError("RedNet answer belongs to another capture")
    for k in ("ms", "peak_rss_mib"):
        if type(data.get(k)) not in (int, float) or not math.isfinite(data[k]) or data[k] < 0:
            raise ValueError("invalid RedNet runtime measurement")
    if scene:
        names = data.get("top5")
        if not isinstance(names, list) or len(names) != 5 or any(not isinstance(n, str) or not n for n in names):
            raise ValueError("expected five scene labels")
        return tuple(names)
    h, w = body["h"], body["w"]
    mask = np.frombuffer(_decode(data.get("stairs_u8_b64"), h * w), np.uint8).reshape(h, w)
    if np.any(mask > 1):
        raise ValueError("non-binary stair mask")
    return mask.astype(bool)
