"""Fleet messages to and from text, so they travel as std_msgs/String.

Most messages are JSON. Grid cells go as zlib-compressed int8 in base64: a
mostly-unknown 2.5D patch compresses tenfold or more. A PoseReport, the most
frequent message, is packed binary in base64 behind POSE_MARKER (~37 B, not
~160 B of JSON); positions and yaw lose nothing at float32 below 1 km.
No custom ROS message package is needed.
"""
from __future__ import annotations

import base64
import dataclasses
import json
import struct
import zlib

import numpy as np

from sparx_agency.core.planning.exploration.fleet.messages import (
    Capabilities, Detection, FailedViewpoint, GridPatch, Intent, PoseReport, RegionDone, Status)

MESSAGE_TYPES = {cls.__name__: cls for cls in (
    Capabilities, Detection, FailedViewpoint, GridPatch, Intent, PoseReport, RegionDone, Status)}

POSE_MARKER = "P"
# The stamp stays float64: Sphera stamps are epoch seconds, which float32 rounds to minutes.
_POSE_BODY = struct.Struct("<dffff")


def kind_of(text: str) -> str:
    """The message type name, without decoding the whole message."""
    if text.startswith(POSE_MARKER):
        return "PoseReport"
    try:
        return json.loads(text).get("type", "unknown")
    except (ValueError, AttributeError):
        return "unknown"


def encode(message) -> str:
    kind = type(message).__name__
    if kind not in MESSAGE_TYPES:
        raise TypeError("Not a fleet message: %r" % kind)
    if isinstance(message, PoseReport):
        return POSE_MARKER + _pack_pose(message)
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
    if text.startswith(POSE_MARKER):
        return _unpack_pose(text[len(POSE_MARKER):])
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


def _pack_pose(pose: PoseReport) -> str:
    drone_id = pose.drone_id.encode("utf-8")
    if len(drone_id) > 255:
        raise ValueError("drone_id longer than 255 bytes")
    body = bytes([len(drone_id)]) + drone_id + _POSE_BODY.pack(pose.stamp_s, pose.x, pose.y, pose.z, pose.yaw)
    return base64.b64encode(body).decode("ascii")


def _unpack_pose(packed: str) -> PoseReport:
    try:
        body = base64.b64decode(packed, validate=True)
        id_end = 1 + body[0]
        drone_id = body[1:id_end].decode("utf-8")
        stamp_s, x, y, z, yaw = _POSE_BODY.unpack(body[id_end:])
    except (ValueError, IndexError, struct.error) as error:
        raise ValueError("Malformed fleet message: %s" % error) from None
    return PoseReport(drone_id, stamp_s, x, y, z, yaw)
