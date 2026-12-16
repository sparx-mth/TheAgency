"""Regressions for priority loops; fake detections, real ASCENT policy and geometry."""
from dataclasses import replace

import numpy as np
import pytest

from sparx_agency.core.planning.object_search.interfaces import Detection
from sparx_agency.core.planning.object_search.tests.pigeon_fixtures import at
from sparx_agency.core.planning.object_search.tests.test_ascent_closing import build
from sparx_agency.core.planning.object_search.tests.test_ascent_instance_recovery import LEFT, RIGHT
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction as A


def test_alternating_negatives_retire_independently_and_can_reenter_after_motion():
    """X7HyMhZNoso/96: A/B/A/B cannot buy 498 fresh attempts. O(frames)."""
    p, ep, det, vlm = build(*([0.] * 12))
    c = p.closing
    for i in range(1, 10):
        det.detect = lambda rgb, i=i: [LEFT if i % 2 else RIGHT]
        obs = at(ep, i)
        p.plan(obs)
        p.notify_action(obs, A.TURN_LEFT if i % 2 else A.TURN_RIGHT)
    assert not c.active and p._action_owner != 'target_closing'
    assert c.counts['rejected_views'] == 2 and len(vlm.checks) == 4
    assert len(c.bank.tracks) == 2 and all(t.retired_from for t in c.bank.tracks.values())
    det.detect = lambda rgb: [LEFT]
    p.plan(at(ep, 30))  # time alone is not a new viewpoint
    assert not c.active
    obs = at(ep, 31, x=.55)
    # Reproject this same real surface after moving forward; don't move the target.
    det.detect = lambda rgb: [Detection('chair', .9, (33., 170., 204., 310.))]
    p.plan(obs)
    assert c.active and c.track.id == 1 and c.track.rejected_views == 0 and not c.locked


def test_negative_capture_not_charged_twice_and_new_yes_can_repair_it():
    """A stored crop is one vote, even across a spawn interrupt. O(1)."""
    p, ep, det, vlm = build(.01, .96)
    p.plan(at(ep, 1))
    p.plan(at(ep, 2))
    t = p.closing.track
    p.closing.interrupt_for_spawn(at(ep, 2))
    det.confidence = 0.
    p.plan(at(ep, 3))
    assert p.closing.track is t and not t.verified and t.rejected_views == 1
    assert len(vlm.checks) == 1
    det.confidence = .95
    p.plan(at(ep, 4))
    assert p.closing.track is t and p.closing.locked
    assert p.closing.track.rejected_views == 0
    p.closing.interrupt_for_spawn(at(ep, 4))
    assert not t.verified


@pytest.mark.parametrize('edge', [False, True])
def test_relooks_require_translation_not_bearing_churn_or_time(edge):
    """Z6MFQCViBuw/68 and 2azQ1b91cZZ/23: new yaw is not parallax. O(frames)."""
    p, ep, det, _ = build()
    sides = (Detection('chair', .9, (0., 180., 90., 280.)),
             Detection('chair', .9, (550., 180., 640., 280.)))
    for step, x, expected in [(1, 0, True), (2, 0, False), (3, 0, False),
                              (21, 0, False), (22, .25, False), (23, .5, True)]:
        obs = at(ep, step, x=x)
        if not edge:
            obs = replace(obs, depth_m=np.full_like(obs.depth_m, np.inf))
        det.detect = lambda rgb, step=step: [sides[step % 2]]
        cmd = p.plan(obs)
        assert (cmd.info.get('kind') == 'target_box_relook') == expected
        assert not cmd.stop
        if edge:
            assert p.closing.trace['boxes'][0]['drop'] == 'cloud_pruned'
        p.notify_action(obs, A.TURN_RIGHT)
    det.detect = lambda rgb: [LEFT]
    p.plan(at(ep, 24, x=.5))
    assert p.closing.track is not None and p.closing.phase == 'CLOSE'


def test_emitted_budget_survives_switches_and_brief_releases_but_not_real_search():
    """Charge actual commands, not observations or duplicate callbacks. O(frames)."""
    p, ep, det, _ = build(*([.96] * 8))
    c = p.closing
    c.timeout_steps = 3
    for step, box in enumerate((LEFT, RIGHT, LEFT), 1):
        det.detect = lambda rgb, box=box: [box]
        obs = at(ep, step)
        p.plan(obs)
        assert c.active
        p.notify_action(obs, A.TURN_RIGHT)
        p.notify_action(obs, A.TURN_RIGHT)
        if step == 2:
            c.interrupt_for_spawn(obs)
    for step in (4, 5):
        p.plan(at(ep, step))
        assert not c.active and p._action_owner != 'target_closing'
    assert c.counts['timeouts'] == 1 and c.counts['pursuit_actions'] == 3
    p.plan(at(ep, 3 + c.bank.cooldown + 1))
    assert c.active and not c.locked


def test_budget_still_permits_verified_arrival():
    """A just-completed approach need not buy one more motion action to STOP. O(1)."""
    p, ep, det, _ = build(.96)
    p.closing.timeout_steps = 1
    obs = at(ep, 1)
    p.plan(obs)
    p.notify_action(obs, A.MOVE_FORWARD)
    det.confidence = 0.
    command = p.plan(at(ep, 2, x=1.5))
    assert command.stop and command.info['kind'] == 'target_stop'
    assert p.closing.counts['pursuit_actions'] == 1


def test_switches_with_verifier_errors_cannot_spin_or_fake_negatives(monkeypatch):
    """Release an unproductive stationary spell even without a valid verdict. O(frames)."""
    p, ep, det, _ = build()
    c = p.closing
    monkeypatch.setattr(c.verifier, 'score_view', lambda jpeg: None)
    for step in range(1, 20):
        det.detect = lambda rgb, step=step: [LEFT if step % 2 else RIGHT]
        obs = at(ep, step)
        p.plan(obs)
        p.notify_action(obs, A.TURN_RIGHT)
    assert not c.active and c.counts['verification_error'] and not c.counts['verification_rejected']
    assert not c.counts['rejected_views']
    p.plan(at(ep, 20, x=.5))
    assert c.active
