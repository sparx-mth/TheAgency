import base64
import json
import math
import struct

import numpy as np
import pytest

from sparx_agency.core.planning.exploration.fleet import (
    FREE, OCCUPIED, UNKNOWN, Capabilities, Detection, FailedViewpoint, GridPatch, Intent, PoseReport,
    RegionDone, Status)
from sparx_agency.core.planning.exploration.fleet.codec import decode, encode, kind_of

EXAMPLES = [
    Capabilities("d1", "sjtu", math.radians(75), 10.0, 1.2, 0.5, 0.26),
    Intent("d1", 2.0, 3.0, 4.0, 1.0, ((0.0, 0.0), (1.5, 2.5))),
    FailedViewpoint("d2", 2.5, 1.0, 1.0, -1.0),
    Detection("d2", 3.0, "barrel", 5.0, 6.0, 0.4, 0.8),
    RegionDone("d1", 4.0, "room_2"),
    Status("d2", 4.5, "exploring", stuck=True),
]


@pytest.mark.parametrize("message", EXAMPLES, ids=lambda m: type(m).__name__)
def test_every_plain_message_round_trips(message):
    assert decode(encode(message)) == message


def test_pose_is_packed_small_and_keeps_an_epoch_stamp_exact():
    pose = PoseReport("R1", 1766503291.123456, -3.2345678901, 12.987654321, 1.3456789, -2.0123456789)
    text = encode(pose)
    back = decode(text)
    assert len(text) <= 40
    assert back.drone_id == "R1" and back.stamp_s == pose.stamp_s
    for name in ("x", "y", "z", "yaw"):
        assert getattr(back, name) == pytest.approx(getattr(pose, name), abs=1e-5)


def test_kind_is_read_without_decoding():
    assert kind_of(encode(PoseReport("d1", 1.5, 1.0, 2.0, 1.2, 0.3))) == "PoseReport"
    for message in EXAMPLES:
        assert kind_of(encode(message)) == type(message).__name__
    assert kind_of("not json") == "unknown"


def test_malformed_pose_is_refused():
    good = encode(PoseReport("d1", 1.5, 1.0, 2.0, 1.2, 0.3))
    for bad in ("P", "P!!!", good[:-8], "P" + "AAAA"):
        with pytest.raises(ValueError, match="Malformed"):
            decode(bad)
    nan_stamp = bytes([2]) + b"d1" + struct.pack("<dffff", float("nan"), 0, 0, 0, 0)
    with pytest.raises(ValueError, match="stamp_s"):
        decode("P" + base64.b64encode(nan_stamp).decode())


def test_grid_patch_round_trips_and_compresses():
    cells = np.full((60, 80), UNKNOWN, np.int8)
    cells[10:20, 5:40] = FREE
    cells[20, 5:40] = OCCUPIED
    patch = GridPatch("d1", 1.0, 0.1, (12, 34), cells)
    text = encode(patch)
    back = decode(text)
    assert back.origin_cell == (12, 34) and back.drone_id == "d1"
    np.testing.assert_array_equal(back.cells, cells)
    assert len(text) < cells.size / 4


def test_malformed_or_unknown_text_is_refused():
    with pytest.raises(ValueError, match="Malformed"):
        decode("not json")
    with pytest.raises(ValueError, match="Unknown fleet message type"):
        decode(json.dumps({"type": "Video", "fields": {}}))
    with pytest.raises(TypeError):
        encode(object())


def test_decoded_values_are_still_validated():
    text = encode(Detection("d1", 0.0, "barrel", 0, 0, 0, 0.5)).replace('"confidence":0.5', '"confidence":7')
    with pytest.raises(ValueError, match="confidence"):
        decode(text)
