"""Release seeds, projection, polarity, evidence expiry and independent outage fixtures."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sparx_agency.core.planning.object_search.frontier_views.tests.rig import pose
from sparx_agency.core.planning.object_search.interfaces import Detection
from sparx_agency.core.planning.object_search.perception.stair_semantics import (
    EvidenceGrid, StairPerception, geometry_observation, inverted_depth, normalized_depth)
from sparx_agency.core.planning.object_search.tests.fixtures import body_actions, episode, frame
from sparx_agency.core.planning.object_search.tests.pigeon_fixtures import BoxSegmenter
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError


class Red:
    def __init__(self):
        self.mask = np.zeros((480, 640), bool)

    def stairs(self, step, rgb, depth):
        return self.mask


def rig():
    red = Red()
    stairs = StairPerception(red, BoxSegmenter(), EvidenceGrid((-10., -10.), 400, 400))
    detections = (Detection("stairs", .59, (10, 10, 100, 100)), Detection("chair", .91, (20, 20, 300, 300)),
                  Detection("staircase", .6, (0, 0, 500, 400)))
    return stairs, SimpleNamespace(step=0, raw=detections, detector_evidence={}, masks={"target": True})


def test_original_gate_and_separate_target_ownership():
    stairs, cycle = rig()
    obs = frame(episode(), 0, 2.)
    stairs.rednet.mask[15, :20] = True
    stairs.observe(obs, cycle, 0, 0, 0.)
    assert not stairs.seed.any() and list(stairs.masks) == [2]
    stairs.rednet.mask[15, 20] = True
    cycle.step = 1
    stairs.observe(replace(obs, step=1), cycle, 0, 0, 0.)
    assert stairs.seed.sum() == 21 and stairs.boxes[0]["fraction"] == 21 / 200000
    assert cycle.masks == {"target": True}
    cycle.step = 2
    stairs.rednet.mask[:] = False
    stairs.rednet.mask[440, :50] = True
    stairs.observe(replace(obs, step=2), cycle, 0, 0, 0.)
    assert not stairs.seed.any()


def test_depth_is_normalized_once_and_proposals_are_not_measurements():
    obs = frame(episode(), 0, 4.1)
    obs.depth_m[0, :5] = (.5, 0., np.inf, np.nan, 5.)
    fill = np.zeros_like(obs.depth_m, bool)
    fill[1:10, 1:10] = True
    obs = replace(obs, depth_filled=fill)
    norm, measured = normalized_depth(obs)
    inv = inverted_depth(obs, norm, measured)
    assert np.allclose(norm[0, :5], (0, 0, 1, 1, 1))
    assert not measured[0, :5].any() and not measured[fill].any()
    assert norm[10, 10] == pytest.approx(.8) and inv[10, 10] == pytest.approx(1.4)
    assert np.isnan(geometry_observation(obs).depth_m[fill]).all() and obs.depth_m[5, 5] == pytest.approx(4.1)
    stairs, cycle = rig()
    cycle.raw = ()
    proposals = stairs.observe(replace(obs, pose=pose(0, 0, pitch_deg=30)), cycle, 0, 0, 0.)
    assert {e.source for e in proposals} == {"drop", "inverted"}
    assert all(e.direction == -1 and not e.measured_pixels for e in proposals)


@pytest.mark.parametrize("pitch,sign", [(-30, 1), (0, 1), (30, -1), (60, -1)])
def test_signed_fusion_and_expiry(pitch, sign):
    stairs, cycle = rig()
    obs = frame(episode(body_actions(True)), 0, 2., pose(0, 0, pitch_deg=pitch))
    stairs.rednet.mask[:400, :500] = True
    events = stairs.observe(obs, cycle, 0, 0, 0.)
    event, = [e for e in events if e.source == "semantic"]
    assert event.direction == sign and event.box_index == 2 and event.overlap == 1.
    assert event.measured_pixels == 200000 and event.centre_xy[0] > 0
    assert stairs.observe(obs, cycle, 0, 0, 0.) is events and stairs.counts["rednet_calls"] == 1
    cycle.step, cycle.raw, cycle.detector_evidence = 100, (), {"skipped": "backoff"}
    stairs.observe(replace(obs, step=100), cycle, 0, 0, 0.)
    assert not stairs.layers[0, sign, "semantic"] and not stairs.seed.any() and not stairs.answered


def test_component_area_not_image_threshold():
    grid = EvidenceGrid((0., 0.), 100, 100)
    assert not grid.components(set(range(20)), .18)
    assert not grid.components(set(range(0, 4000, 101)), .18, 100)
    pieces = grid.components(set(range(10)) | set(range(5050, 5062)), .18)
    assert list(map(len, pieces)) == [12, 10] and min(pieces[0]) == 5050


def test_backoff_is_independent_and_fatal_identity_is_not_swallowed(monkeypatch):
    stairs, cycle = rig()
    obs = frame(episode(), 0)
    def offline(*args):
        raise TimeoutError()
    monkeypatch.setattr(stairs.rednet, "stairs", offline)
    for step, until in ((0, 25), (1, 25), (25, 75), (75, 175), (175, 375), (375, 575)):
        cycle.step = step
        stairs.observe(replace(obs, step=step), cycle, 0, 0, 0.)
        assert stairs.until["rednet"] == until and not stairs.answered
    assert stairs.counts["stair_sam_calls"] == 6 and stairs.counts["rednet_calls"] == 5
    def drift(*args):
        raise ObjNavInternalError("model changed")
    monkeypatch.setattr(stairs.rednet, "stairs", drift)
    cycle.step = 575
    with pytest.raises(ObjNavInternalError):
        stairs.observe(replace(obs, step=575), cycle, 0, 0, 0.)
