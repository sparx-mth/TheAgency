"""The core owns action delivery, not an imitation of the native decision tree."""
from dataclasses import replace

import numpy as np
import pytest

from sparx_agency.core.planning.object_search.closing.ascent_handoff import AscentStep, action_command
from sparx_agency.core.planning.object_search.closing.target_closing import TargetClosingSettings
from sparx_agency.core.planning.object_search.interfaces import Detection
from sparx_agency.core.planning.object_search.policy import RPTSearchPolicy
from sparx_agency.core.planning.object_search.settings import RPTSettings
from sparx_agency.core.planning.object_search.tests.fixtures import FakeLLM, benchmark_camera, body_actions, frame
from sparx_agency.core.planning.objnav.action_converter.converter import DiscreteActionConverter
from sparx_agency.core.planning.objnav.agent.headless_agent import HeadlessObjNavAgent
from sparx_agency.core.planning.objnav.labels.datasets.mp3d import mp3d_label_mapper
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction as A
from sparx_agency.core.planning.objnav.types.command import NavigationCommand
from sparx_agency.core.planning.objnav.types.episode import ObjNavEpisode
from sparx_agency.core.planning.objnav.types.pose import AgentPose


class FrontierOnly(FakeLLM):
    def chat_json(self, system, user, **kwargs):
        assert 'Seems like there is' not in user
        return super().chat_json(system, user, **kwargs)


class Script:
    def __init__(self, *rows):
        self.rows = rows

    def reset(self, episode):
        self.episode, self.received, self.actions = episode, [], []

    def step(self, obs):
        assert obs.step == len(self.actions) == len(self.received)
        self.received.append(obs.step)
        action, mode, extra = self.rows[obs.step]
        trace = dict(step=obs.step, confirmed=False, kind=mode, mode=mode, detector={}, segmentation=[])
        trace.update(extra)
        target = Detection('chair', .85, (20.125, 3., 92., 65.5))
        return AscentStep(action, trace, (target,), (), (np.ones(obs.rgb.shape[:2], bool),))

    def emitted(self, action):
        self.actions.append(action)


def build(*rows):
    script = Script(*rows)
    params = RPTSettings(map_size_m=20., segmentation=True, target_closing=TargetClosingSettings(method='ascent'))
    policy = RPTSearchPolicy(None, FrontierOnly(), params, ascent=script)
    episode = ObjNavEpisode('scene/0', 'scene', 'mp3d_v1', 'val', 'chair', benchmark_camera(), body_actions(True), 500)
    agent = HeadlessObjNavAgent(policy, mp3d_label_mapper())
    agent.reset(episode)
    return agent, policy, script


@pytest.mark.parametrize('action', list(A))
def test_exact_action_through_converter(action):
    pose, spec = AgentPose(1., 2., 0., -1.), body_actions(True)
    command = action_command(action, pose, spec, {})
    assert DiscreteActionConverter(spec).step(pose, command).action == action


def test_no_silent_fallback_to_local_closing():
    with pytest.raises(ValueError, match='pinned native'):
        RPTSearchPolicy(None, FakeLLM(), RPTSettings(segmentation=True, target_closing=TargetClosingSettings(method='ascent')))


def test_initialization_target_and_same_frame_release(monkeypatch):
    rows = [(A.TURN_LEFT, 'initialize', {})] * 13
    rows += [(A.MOVE_FORWARD, 'navigate', {}), (None, 'navigate', {'rejection': 'unverified'}),
             (A.STOP, 'navigate', {'kind': 'target_stop', 'target_stop': True, 'stop': 'near_delta', 'confirmed': True})]
    agent, policy, script = build(*rows)
    calls = []

    def search(obs, world, confirmed):
        calls.append(obs.step)
        return NavigationCommand.hold(final_yaw=obs.pose.yaw - script.episode.action_spec.turn_angle_rad)

    monkeypatch.setattr(policy, '_search', search)
    for step, (action, mode, _) in enumerate(rows):
        obs = frame(script.episode, step, depth=2.)
        decision = agent.act(obs)
        assert decision.action == (A.TURN_RIGHT if action is None else action)
        assert policy.plan(obs) is policy._decision_command  # logging the same step cannot cause a second call
        assert policy.closing.active == (mode == 'navigate' and action is not None)
    assert calls == [14] and script.received == list(range(16))
    assert script.actions[-3:] == [A.MOVE_FORWARD, A.TURN_RIGHT, A.STOP]
    assert policy.closing.last_release == 'unverified'
    assert policy.closing.phase == 'STOP' and policy.closing.locked
    assert policy.closing.counts['takeovers'] == 2 and policy.closing.counts['releases'] == 1


def test_no_local_motion_filter_or_confirmation_requirement_on_a_pointnav_action(monkeypatch):
    agent, policy, script = build((A.MOVE_FORWARD, 'navigate', {}),
                                  (A.STOP, 'navigate', {'target_stop': True, 'stop': 'pointnav'}))
    monkeypatch.setattr(policy.camera_control, 'apply', lambda *args: pytest.fail('second pitch owner'))
    for step, expected in enumerate((A.MOVE_FORWARD, A.STOP)):
        obs = frame(script.episode, step, depth=2.)
        obs = replace(obs, rgb=np.full_like(obs.rgb, 173))
        decision = agent.act(obs)
        assert decision.action == expected
        assert not policy.closing.locked and np.all(obs.rgb == 173)
    assert policy.closing.counts['blocked_forward'] == 1


def test_missing_mask_is_not_a_box_depth_fallback(monkeypatch):
    agent, policy, script = build((A.TURN_LEFT, 'initialize', {}))
    step = script.step
    monkeypatch.setattr(script, 'step', lambda obs: replace(step(obs), masks=()))
    with pytest.raises(RuntimeError, match='Incomplete'):
        agent.act(frame(script.episode, 0, depth=2.))
    assert not script.actions


@pytest.mark.parametrize('action,mode,expected', [(A.LOOK_UP, 'stair_or_pitch', A.LOOK_UP),
                                                  (A.MOVE_FORWARD, 'explore', A.MOVE_FORWARD),
                                                  (None, 'stair_or_pitch', A.TURN_RIGHT)])
def test_alignment_and_search_handoffs_do_not_cancel_frontier(monkeypatch, action, mode, expected):
    agent, policy, script = build((action, mode, {'delegated': mode == 'explore' or action is None}))
    releases = []
    monkeypatch.setattr(policy.frontiers, 'release', releases.append)
    monkeypatch.setattr(policy, '_search', lambda *args: NavigationCommand.hold(
        final_yaw=-script.episode.action_spec.turn_angle_rad))
    assert agent.act(frame(script.episode, 0, depth=2.)).action == expected
    assert script.actions == [expected]
    assert not policy.closing.active and policy.closing.counts['takeovers'] == 0
    assert 'target_closing' not in releases
