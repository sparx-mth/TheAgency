from unittest.mock import Mock, sentinel

import pytest

from sparx_agency.core.planning.object_search.tests.fixtures import FakeDetector, FakeLLM, frame, make_policy
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction
from sparx_agency.core.planning.objnav.types.command import NavigationCommand


@pytest.fixture
def agent():
    return make_policy(FakeDetector("bed"), FakeLLM(), warmed_up=False)


def test_observed_policy_plans_only_once_per_step(agent):
    policy, episode = agent
    policy._plan = Mock(return_value=NavigationCommand.hold(info={"kind": "test"}))
    obs = frame(episode, 0, depth=2.0)
    command = policy.plan(obs)
    assert policy.plan(obs) is command
    policy._plan.assert_called_once_with(obs)
    policy.plan(frame(episode, 1, depth=2.0))
    assert policy._plan.call_count == 2


def test_observed_policy_records_each_action_once_and_rejects_regression(agent):
    policy, episode = agent
    policy.kinematic.note_action = Mock()
    obs = frame(episode, 1, depth=2.0)
    for _ in range(2):
        policy.notify_action(obs, DiscreteAction.TURN_LEFT)
    policy.kinematic.note_action.assert_called_once_with(obs, DiscreteAction.TURN_LEFT)
    with pytest.raises(ValueError, match="Action ledger regressed"):
        policy.notify_action(frame(episode, 0, depth=2.0), DiscreteAction.TURN_LEFT)


def test_rpt_refreshes_but_releases_frontier_during_target_closing(agent):
    policy, episode = agent
    obs = frame(episode, 0, depth=2.0)
    policy.closing = Mock(active=True)
    policy.frontiers = Mock(target=None)
    policy._observe_search(obs, sentinel.world)
    policy.frontiers.refresh.assert_called_once_with(obs, sentinel.world, on_floor=True)
    policy.frontiers.release.assert_called_once_with("target_closing")
    policy.frontiers.score.assert_not_called()


def test_rpt_falls_back_only_when_frontiers_return_no_command(agent):
    policy, episode = agent
    obs = frame(episode, 0, depth=2.0)
    policy.frontiers.plan = Mock(side_effect=[sentinel.frontier, None])
    fallback = NavigationCommand.hold(info={"kind": "probe"})
    policy.fallback.plan = Mock(return_value=fallback)
    assert policy._explore(obs, sentinel.world) is sentinel.frontier
    policy.fallback.plan.assert_not_called()
    assert policy._explore(obs, sentinel.world) is fallback
    policy.fallback.plan.assert_called_once()
