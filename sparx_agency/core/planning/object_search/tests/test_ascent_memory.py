"""ASCENT geometry has a shorter lifetime than an established identity."""
from dataclasses import replace
import math

import numpy as np
import pytest

from sparx_agency.core.planning.object_search.tests.pigeon_fixtures import at
from sparx_agency.core.planning.object_search.tests.test_ascent_closing import build


def test_dormant_footprint_requires_new_depth_and_new_verdict():
    """A returning close observation of the same object is not a first-ever sighting. O(frames)."""
    p, ep, det, vlm = build(.99, .99)
    p.plan(at(ep, 1))
    p.plan(at(ep, 2))
    t = p.closing.track
    assert t.verified
    det.confidence = 0.
    assert not p.plan(at(ep, 9, x=1.5)).stop
    assert not p.closing.active and t.id in p.closing.bank.tracks
    assert t.jpeg is None and t.support is None and not t.verified and not t.cloud.trusted
    assert t.cloud.previous_goal is None and t.cloud.terminal_xyz is None
    det.confidence = .95
    cmd = p.plan(at(ep, 10, x=1.5))
    assert cmd.stop and cmd.info['track_id'] == t.id and cmd.info['verified_view'] == 10
    assert len(vlm.checks) == 2 and p.closing.trace['range_source']['step'] == 10


def test_dormant_identity_is_bounded_and_does_not_merge_neighbors():
    """A gap cannot move the fixed anchor or preserve an episode-wide exemption. O(frames)."""
    p, ep, det, _ = build(.99)
    p.plan(at(ep, 1))
    p.plan(at(ep, 2))
    original = p.closing.track.id
    det.confidence = 0.
    p.plan(at(ep, 9))
    det.confidence = .95
    obs = at(ep, 10)
    p.plan(replace(obs, depth_m=obs.depth_m + .35))
    assert p.closing.track.id != original
    p.closing.bank.expire(20)
    assert original not in p.closing.bank.tracks


@pytest.mark.parametrize('depth,filled,yaw,expected', [
    (1.8, False, 0., 'contradicted'), (.54, False, 0., 'occluded'),
    (1.8, True, 0., 'unknown'), (np.inf, False, 0., 'unknown'),
    (5., False, 0., 'unknown'), (np.nan, False, 0., 'unknown'),
    (1.8, False, math.pi, 'unknown'), (.85, False, 0., 'supported')])
def test_only_current_measured_rays_can_contradict_a_surface(depth, filled, yaw, expected):
    """Consecutive attempted forward lets a near, verified observation request STOP. O(pixels)."""
    from sparx_agency.core.planning.objnav.types.actions import DiscreteAction as A
    from sparx_agency.core.planning.objnav.types.command import NavigationCommand

    p, ep, det, _ = build(.95)
    p.plan(at(ep, 1))
    det.confidence = 0.
    obs = at(ep, 2, x=1.18)
    p.closing.walk.to_target = lambda *a: NavigationCommand.follow([(1.18, 0.), (2., 0.)])
    p.plan(obs)
    p.notify_action(obs, A.MOVE_FORWARD)
    obs = at(ep, 3, x=1.18, yaw=yaw)
    obs = replace(obs, depth_m=np.full_like(obs.depth_m, depth),
                  depth_filled=np.full(obs.depth_m.shape, filled, bool))
    p.closing.observe(obs)
    assert p.closing.trace['range_visibility'] == expected
    assert p.closing.terminal == (expected in ('unknown', 'supported'))
    if expected == 'occluded':
        assert not p.closing.active and not p.closing.counts['rejected_views']
        assert p.closing.bank.tracks[1].retired_from is None
    elif expected == 'contradicted':
        assert not p.closing.active and not p.closing.bank.tracks
