"""Fleet messages to and from JSON text, so they travel as std_msgs/String.

Grid cells go as zlib-compressed int8 in base64: a mostly-unknown 2.5D patch
compresses tenfold or more. No custom ROS message package is needed.
"""
from __future__ import annotations

import base64
import dataclasses
import json
import zlib

import numpy as np

from sparx_agency.core.planning.exploration.fleet.messages import (
    Capabilities, Detection, FailedViewpoint, GridPatch, Intent, PoseReport, RegionDone, Status)

MESSAGE_TYPES = {cls.__name__: cls for cls in (
    Capabilities, Detection, FailedViewpoint, GridPatch, Intent, PoseReport, RegionDone, Status)}


def encode(message) -> str:
    kind = type(message).__name__
    if kind not in MESSAGE_TYPES:
        raise TypeError("Not a fleet message: %r" % kind)
    fields = {f.name: getattr(message, f.name) for f in dataclasses.fields(message)}
    if isinstance(message, GridPatch):
        cells = np.ascontiguousarray(message.cells, dtype=np.int8)
        fields["cells"] = {"shape": list(cells.shape),
                           "zlib_b64": base64.b64encode(zlib.compress(cells.tobytes(), 6)).decode("ascii")}
        fields["origin_cell"] = [int(c) for c in message.origin_cell]
    if isinstance(message, Intent):
        fields["route"] = [list(point) for point in message.route]
    return json.dumps({"type": kind, "fields": fields}, separators=(",", ":"))


def decode(text: str):
    try:
        envelope = json.loads(text)
        kind, fields = envelope["type"], dict(envelope["fields"])
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError("Malformed fleet message: %s" % error) from None
    if kind not in MESSAGE_TYPES:
        raise ValueError("Unknown fleet message type %r" % kind)
    if kind == "GridPatch":
        packed = fields["cells"]
        raw = zlib.decompress(base64.b64decode(packed["zlib_b64"]))
        fields["cells"] = np.frombuffer(raw, dtype=np.int8).reshape(packed["shape"]).copy()
        fields["origin_cell"] = tuple(fields["origin_cell"])
    if kind == "Intent":
        fields["route"] = tuple(tuple(point) for point in fields.get("route", ()))
    return MESSAGE_TYPES[kind](**fields)
