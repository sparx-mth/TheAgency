"""Native boundary tests: run only in the ASCENT environment with an available GPU."""
from importlib import import_module
import math
import os

import numpy as np
import pytest

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.evidence import Evidence
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.pipeline import PENDING, _adapter
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.reference import (
    checkout, load_reference, source_context)


pytestmark = pytest.mark.skipif(os.getenv('ASCENT_NATIVE_TESTS') != '1', reason='requires the pinned native runtime')


@pytest.fixture(scope='module')
def release():
    return load_reference(checkout())


@pytest.fixture
def memory(release):
    params = release[1].habitat_baselines.rl.policy.main_agent
    cls = import_module('ascent.mapping.object_point_cloud_map').ObjectPointCloudMap
    return cls(erosion_size=params.object_map_erosion_size, size=1600)


def test_real_mask_erosion_dbscan_and_first_sighting_below_one_metre(memory):
    depth = np.full((480, 640), .1, np.float32)  # 0.95 m
    mask = np.zeros_like(depth, dtype=np.uint8)
    mask[225:255, 305:335] = 1
    transform = np.eye(4)
    transform[:3, 3] = (10., -5., .88)
    for n in (1, 2):
        memory.update_map('chair', depth, mask, transform, .5, 5., 390., 390.)
        cloud = memory.clouds['chair']
        assert cloud.shape == (n * 20 * 20, 4)
        assert np.allclose(cloud[:, 0], 10.95) and np.all(cloud[:, 3] == 1.)
    memory._disabled_object_map[:] = memory._map
    memory.clouds.clear()
    memory.update_map('chair', depth, mask, transform, .5, 5., 390., 390.)
    assert not memory.has_object('chair')


def test_half_metre_gate_is_after_marking(memory, monkeypatch):
    monkeypatch.setattr(memory, '_extract_object_cloud', lambda *a: np.array([[.5, 0., 0.]]))
    memory.update_map('chair', None, np.ones((20, 20), np.uint8), np.eye(4), .5, 5., 390., 390.)
    assert memory._map.sum() == 1 and not memory.clouds


def test_cone_prunes_entire_group_and_prefers_trusted_points(memory):
    points = np.array([[4, 0, 0, .2], [5, 0, 0, .2], [3, 3, 0, .3], [5, 1, 0, 1.]])
    memory.clouds['chair'] = points.copy()
    transform = np.eye(4)
    transform[0, 3] = 1.5
    memory.update_explored(transform, 5., math.pi / 2)
    np.testing.assert_array_equal(memory.clouds['chair'], points[2:])
    np.testing.assert_array_equal(memory.get_target_cloud('chair'), points[3:])


def test_xy_hysteresis_and_xyz_nearest_are_distinct(memory):
    memory.clouds['chair'] = np.array([[2.6, 0, 0, 1], [2.25, 0, 2, 1]])
    memory.last_target_coord = np.array([2.6, 0])
    assert memory.get_best_object('chair', np.zeros(2))[0] == 2.6
    assert memory.get_best_object('chair', np.array([2., 0.]))[0] == 2.25
    assert memory._get_closest_point(memory.get_target_cloud('chair'), np.array([2., 0., 0.]))[0] == 2.6


@pytest.fixture(scope='module')
def actor(release):
    base, config, _ = release
    with source_context(checkout()):
        policy = _adapter(base).from_config(config, import_module('gym').spaces.Discrete(6))
        policy.eval()
        policy.evidence = Evidence(policy)
    return policy


@pytest.mark.parametrize('distance,previous,confirmed,expected', [
    (.6, np.inf, False, PENDING), (.6, np.inf, True, 0), (.77, .8, True, 0),
    (.77, .8, False, PENDING), (.77, np.inf, False, 1), (1., .95, True, PENDING)])
def test_actual_hundredth_navigation_decision(actor, distance, previous, confirmed, expected):
    torch = import_module('torch')
    actor._reset(0)
    maps = actor._map_controller
    maps._add_floor_map(0, 1)
    other = maps._object_map_list[0][1]
    other._map[4, 1] = True
    current = maps._object_map[0]
    current._map[10, 11] = current._map[30, 31] = True
    current.last_target_coord = np.array([2., 0.])
    current.clouds['chair'] = np.ones((1, 4))
    actor._num_steps[0] = 130
    actor._try_to_navigate[0], actor._try_to_navigate_step[0] = True, 99
    actor.min_distance_xy[0] = previous
    maps.cur_dis_to_goal = [np.float64(distance)]
    maps._double_check_goal[0] = confirmed
    actor._policy_info = [{}]
    actor._observations_cache[0] = {'robot_xy': np.zeros(2), 'robot_heading': 0.,
                                    'nav_depth': torch.ones((1, 480, 640, 1), device=actor.device)}
    actor.evidence.begin(actor, 130)
    with torch.inference_mode():
        result = actor._navigate({}, np.array([2., 0.]), stop=True, env=0, ori_masks=actor._stop_action)
    assert result.item() == expected
    assert actor.evidence.delegated == (expected == PENDING)
    assert any('action' in c for c in actor.evidence.pointnav.calls) == (distance >= 1.)
    if expected == PENDING:
        assert not current.clouds and not current._map.any()
        assert np.argwhere(current._disabled_object_map).tolist() == [[10, 11], [30, 31]]
        assert actor._try_to_navigate_step[0] == 0 and not actor._try_to_navigate[0]
        assert current.last_target_coord.tolist() == [2., 0.] and actor.min_distance_xy[0] == previous
    else:
        assert current.clouds and actor._try_to_navigate_step[0] == 100
    assert other._map[4, 1] and not other._disabled_object_map.any()
    assert maps._double_check_goal[0] == confirmed  # Not reset even by the far timeout.


@pytest.mark.parametrize('step,history,expected', [
    (29, [2] * 29, PENDING), (30, [1] + [2, 3] * 14 + [2], 1), (30, [2] + [1] * 29, 3),
    (499, [2] * 30, 0)])
def test_history_overrides_and_last_step_have_priority_over_explore(actor, monkeypatch, step, history, expected):
    """Control flow only. No detector, BLIP score or response replay is used by this test."""
    torch = import_module('torch')
    batch = import_module('habitat_baselines.utils.common').batch_obs
    actor._reset(0)
    actor._num_steps[0] = step
    actor.history_action[0] = history.copy()
    actor._observations_cache[0] = {}
    maps = actor._map_controller
    maps._target_object[0] = 'chair'
    maps._done_initializing[0] = True
    assert maps._obstacle_map[0]._floor_num_steps == 0
    monkeypatch.setattr(maps, '_update_value_map', lambda *args: None)
    actor.evidence.begin(actor, step)
    obs = dict(rgb=np.zeros((480, 640, 3), np.uint8), depth=np.full((480, 640, 1), .45, np.float32),
               gps=np.zeros(2, np.float32), compass=np.zeros(1, np.float32), heading=np.zeros(1, np.float32),
               objectgoal=np.array([0], np.int64))
    with torch.inference_mode():
        result = actor.act(batch([obs], device=actor.device), None, None, torch.tensor([[True]], device=actor.device))
    assert actor.evidence.delegated and not actor.evidence.proposals
    assert result.actions.item() == actor.history_action[0][-1] == expected
