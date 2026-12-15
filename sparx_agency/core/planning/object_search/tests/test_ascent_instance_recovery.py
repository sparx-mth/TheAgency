from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from sparx_agency.core.planning.environment import OccupancyGrid2D
from sparx_agency.core.planning.object_search.closing.ascent_motion import ApproachMotion, alternative_view
from sparx_agency.core.planning.object_search.closing.ascent_observation import mask_cluster
from sparx_agency.core.planning.object_search.closing.ascent_verifier import candidate_view
from sparx_agency.core.planning.object_search.interfaces import Detection
from sparx_agency.core.planning.object_search.tests.pigeon_fixtures import at
from sparx_agency.core.planning.object_search.tests.test_ascent_closing import build
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction as A
from sparx_agency.core.planning.objnav.types.command import NavigationCommand


LEFT = Detection("chair", .90, (120., 190., 220., 290.))
RIGHT = Detection("chair", .85, (420., 190., 520., 290.))


def test_current_box_switches_without_inheriting_other_instance_verdict_or_route():
    p, ep, det, vlm = build(.95, .04, .91)
    frame = at(ep, 1)
    rgb = np.zeros_like(frame.rgb)
    rgb[:, :260, 0], rgb[:, 400:, 2] = 220, 230
    frame = replace(frame, rgb=rgb)
    det.detect = lambda rgb: [LEFT]
    p.plan(frame)
    p.plan(replace(frame, step=2))
    left = p.closing.track
    assert left.verified and p.closing.goal_xy[1] > 0
    det.detect = lambda rgb: [RIGHT]
    for step in (3, 4):
        assert p.plan(replace(frame, step=step)).info['track_id'] == left.id
    cmd = p.plan(replace(frame, step=5))
    right = p.closing.track
    assert cmd.info['track_id'] == right.id != left.id and not right.verified and not p.closing.locked
    assert p.closing.trace['takeover'] == 'switched' and p.closing.goal_xy[1] < 0
    assert right.cloud.terminal_xyz[1] < 0 and left.cloud.terminal_xyz[1] > 0
    assert right.cloud.terminal_source['bbox'] == RIGHT.xyxy
    assert vlm.images == [candidate_view(rgb, LEFT.xyxy), candidate_view(rgb, RIGHT.xyxy)]
    det.detect = lambda rgb: [LEFT]
    p.plan(replace(frame, step=6))
    assert p.closing.track is left and left.verified and vlm.images[-1] == candidate_view(rgb, LEFT.xyxy)
    assert len(vlm.checks) == 3


def test_one_missing_mask_does_not_hide_the_other_candidate():
    p, ep, det, _ = build()
    det.detect = lambda rgb: [LEFT, RIGHT]
    # One mask due but omitted from the service response.
    segment = p.segmenter.segment
    p.segmenter.segment = lambda rgb, boxes: segment(rgb, boxes[:1])
    p.plan(at(ep, 1))
    trace = p.closing.trace
    assert trace['boxes_status'] == 'mask_missing' and trace['boxes'][1]['drop'] == 'mask_missing'
    assert trace['boxes'][0]['track_id'] == p.closing.track.id and p.closing.active


def test_new_terminal_view_can_veto_previous_yes():
    p, ep, _, vlm = build(.95, .02)
    p.plan(at(ep, 1)); p.plan(at(ep, 2))
    assert p.closing.locked
    cmd = p.plan(at(ep, 3, x=1.48))
    assert not cmd.stop and not p.closing.active and len(vlm.checks) == 2
    assert p.closing.trace['stop'] == 'veto_unverified'
    assert p.closing.trace['verification']['capture_step'] == 3


def test_recovery_selects_a_reachable_side_not_the_blocked_target():
    p, ep, _, _ = build()
    obs = at(ep, 1)
    p.plan(obs)
    c, observed = p.closing, p.last_world
    # A tiny synthetic standing-floor problem: the entire local floor is observed free.
    world = OccupancyGrid2D(np.full_like(observed.grid, observed.values.free), observed.params, values=observed.values)
    with patch.object(p.floor_guard, 'goal_allowed', return_value=True):
        view = alternative_view(c, obs, world)
        assert view.goal is not None and abs(view.goal[1]) >= .5
        cmd = view.advance(c.walk.target, obs, world, 0., lambda xy: abs(xy[1]) >= .3)
    assert cmd and cmd.waypoints and not cmd.stop


@pytest.mark.parametrize('bad_stage', ['mask_erosion', 'depth', 'clustering'])
def test_drop_stage_is_unambiguous(bad_stage):
    _, ep, _, _ = build()
    obs = at(ep, 1)
    mask = np.zeros_like(obs.depth_m, dtype=bool)
    mask[180:280, 270:370] = True
    if bad_stage == 'mask_erosion':
        mask[:, 271:] = False
    elif bad_stage == 'depth':
        obs = replace(obs, depth_m=np.full_like(obs.depth_m, obs.camera.max_depth_m))
    else:
        depth = np.full_like(obs.depth_m, np.inf)
        depth[201:205, 295:300] = 2
        obs = replace(obs, depth_m=depth)
    record = {}
    assert mask_cluster(obs, mask, np.random.default_rng(42), record) is None
    assert record['drop'] == bad_stage


def test_forward_must_belong_to_consecutive_same_track_and_face_it():
    _, ep, _, _ = build()
    m, obs = ApproachMotion(), at(ep, 7)
    command = NavigationCommand.follow([(0., 0.), (2., 0.)])
    for goal, cmd, expected in [((1., 0.), command, True), ((-1., 0.), command, False),
                                ((1., 0.), NavigationCommand.hold(), False)]:
        m.offer(obs, 3, .81, goal, (.81, 0), cmd, ep.action_spec.turn_angle_rad)
        m.emitted(A.MOVE_FORWARD)
        assert m.stalled(8, 3, .8, (0, 0), 1., .1) == expected
        assert not m.stalled(8, 3, .8, (.25, 0), 1., .1)
        assert not m.stalled(8, 4, .8, (0, 0), 1., .1) and not m.stalled(9, 3, .8, (0, 0), 1., .1)


@pytest.mark.parametrize('loop', ['no_route', 'forward_blocked', 'in_place'])
def test_bounded_recovery_then_search_when_no_alternative(loop):
    p, ep, _, _ = build(.96, .96, .96)
    c = p.closing
    route = None if loop == 'no_route' else NavigationCommand.follow([(0., 0.), (2., 0.)])
    with patch.object(c.walk, 'to_target', return_value=route), patch(
            'sparx_agency.core.planning.object_search.closing.ascent_closing.alternative_view') as alternate:
        alternate.return_value.advance.return_value = None
        alternate.return_value.finished = 'expired or unavailable'
        for step in range(1, 13):
            obs = at(ep, step)
            if loop == 'forward_blocked' and step > 1:
                c.note_blocked()
            p.plan(obs)
            if not c.active:
                break
            p.notify_action(obs, A.MOVE_FORWARD if loop == 'forward_blocked' else A.TURN_LEFT)
    assert alternate.call_count == 1 and c.counts['recovery_' + loop] == 1
    assert step <= 11 and not c.active and p._action_owner != 'target_closing'
    assert c.last_release == 'alternate_view_failed'
    assert list(c.bank.tracks.values())[0].jpeg is None
