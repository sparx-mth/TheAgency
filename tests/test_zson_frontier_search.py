from types import SimpleNamespace
from unittest.mock import Mock, sentinel

import pytest

from sparx_agency.core.planning.object_search.tests.fixtures import FakeDetector, FakeLLM, make_policy


@pytest.fixture
def search():
    policy, _ = make_policy(FakeDetector('bed'), FakeLLM(), warmed_up=False)
    return policy.frontiers


def test_active_leg_needs_no_new_score_or_order(search):
    search._continue_leg = Mock(return_value=(sentinel.command, None))
    search.score = Mock()
    search._order = Mock()
    assert search.plan(sentinel.obs, sentinel.world) is sentinel.command
    search.score.assert_not_called()
    search._order.assert_not_called()


def test_unreachable_head_triggers_new_order_over_remaining_scored_nodes(search):
    search._continue_leg = Mock(return_value=(None, None))
    search._candidates = Mock(return_value={1: sentinel.a, 2: sentinel.b, 3: sentinel.unscored})
    search.score = Mock()
    search.scores = {1: 0.8, 2: 0.4}
    attempts = []

    def order(obs, world, nodes):
        attempts.append(set(nodes))
        return sorted(nodes)

    search._order = order
    search._drive = Mock(side_effect=[None, sentinel.command])
    assert search.plan(sentinel.obs, sentinel.world) is sentinel.command
    assert attempts == [{1, 2}, {2}]
    search._drive.assert_called_with(sentinel.obs, sentinel.world, sentinel.b)


@pytest.mark.parametrize('kind, owned', [('frontier/7', True), ('frontier/8', False), ('target', False)])
def test_release_only_clears_matching_route(search, kind, owned):
    policy = search.policy
    policy.route_memory = Mock(kind=kind)
    policy._route, policy._goal = sentinel.route, sentinel.goal
    search.target = SimpleNamespace(node_id=7)
    search.order = [7, 8]
    search.order_bids = {7: 0.7, 8: 0.4}
    search.release('target_closing')
    assert search.current is None and not search.order and not search.order_bids
    if owned:
        policy.route_memory.clear.assert_called_once_with('target_closing')
        assert policy._route is None and policy._goal is None
    else:
        policy.route_memory.clear.assert_not_called()
        assert (policy._route, policy._goal) == (sentinel.route, sentinel.goal)
