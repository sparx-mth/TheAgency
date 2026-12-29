import numpy as np
import pytest

pytest.importorskip('gymnasium')
pytest.importorskip('pygame')

from sparx_agency.tasks.planning.slam_simulator import CoverageRewardWrapper, SLAMEnv
from sparx_agency.tasks.planning.slam_simulator.agents import FrontierAgent, HybridAgent, RandomAgent
from sparx_agency.tasks.planning.slam_simulator.constants import DIRECTION_DELTAS, Action, TileType
from sparx_agency.tasks.planning.slam_simulator.map_generator import compute_reachable_mask
from sparx_agency.tasks.planning.slam_simulator.sensors import CameraSensor
from sparx_agency.tasks.planning.slam_simulator.train_dqn import MAPS, evaluate, run_episode


@pytest.mark.parametrize('facing', DIRECTION_DELTAS)
def test_the_camera_looks_where_the_drone_faces(facing):
    dx, dy = DIRECTION_DELTAS[facing]
    seen = CameraSensor(max_range=5, fov_deg=60).sense((10, 10), facing, np.zeros((21, 21), dtype=np.int8))
    offsets = np.array([(x - 10, y - 10) for x, y, _ in seen if (x, y) != (10, 10)])
    assert (offsets @ [dx, dy] > 0).all()
    assert (dx, dy) in {tuple(o) for o in offsets} and (5 * dx, 5 * dy) in {tuple(o) for o in offsets}


def test_a_wall_hidden_behind_another_wall_does_not_count_as_reachable():
    grid = np.array([[0, 1, 1, 1]], dtype=np.int8)
    assert compute_reachable_mask(grid, [(0, 0)]).tolist() == [[True, True, False, False]]


@pytest.mark.parametrize('name', ['house_32x32.txt', 'house_19x11.txt'])
def test_frontier_exploration_finishes_both_houses_from_the_discovered_map(name):
    result = run_episode(SLAMEnv(num_agents=3, map_path=str(MAPS / name)), FrontierAgent(seed=0))
    assert result['progress'] == 1.0


def test_frontier_beats_the_random_baseline():
    env = SLAMEnv(num_agents=2, max_steps=150, map_path=str(MAPS / 'house_32x32.txt'))
    frontier, walk = (evaluate(env, agent, 1)['progress'] for agent in (FrontierAgent(seed=0), RandomAgent(seed=0)))
    assert frontier > walk + 0.2


def test_drones_claim_different_frontiers():
    grid = np.full((5, 9), TileType.UNKNOWN, dtype=np.int8)
    grid[1:4] = TileType.WALL
    grid[2, 1:8] = TileType.FREE_SPACE
    grid[2, 0] = grid[2, 8] = TileType.UNKNOWN
    obs = dict(global_map=grid, positions=np.array([[3, 2], [3, 2]]), facings=np.array([3, 1]), active=np.ones(2))
    assert FrontierAgent().act(obs).tolist() == [Action.FORWARD, Action.FORWARD]


def test_hybrid_only_hands_its_share_to_the_frontier_agent():
    env = SLAMEnv(num_agents=4, map_path=str(MAPS / 'house_32x32.txt'))
    obs, _ = env.reset()
    lead = {k: v if k == 'global_map' else v[:2] for k, v in obs.items()}
    actions = HybridAgent(0.5, seed=0).act(obs)
    assert actions[:2].tolist() == FrontierAgent(seed=0).act(lead).tolist() and len(actions) == 4


def test_agent_rewards_split_the_team_reward():
    env = SLAMEnv(num_agents=3, map_path=str(MAPS / 'house_32x32.txt'))
    env.reset()
    agent = RandomAgent(seed=1)
    for _ in range(60):
        obs, reward, terminated, _, info = env.step(agent.act(env._get_obs()))
        assert not terminated and info['agent_rewards'].sum() == pytest.approx(reward)


def test_coverage_reward_matches_its_formula():
    env = CoverageRewardWrapper(SLAMEnv(num_agents=2, map_path=str(MAPS / 'house_19x11.txt')), min_spacing=0.0)
    obs, _ = env.reset()
    obs, reward, _, _, info = env.step(np.array([Action.TURN_RIGHT, Action.FORWARD]))
    seen = info['new_cells'] + info['redundant_cells']
    gap = np.linalg.norm(obs['positions'][0] - obs['positions'][1])
    expected = (10 * info['new_cells'] / info['total_reachable'] - 0.02 - 0.3 * info['redundant_cells'] / seen
                + 0.02 * gap - info['collided'].any())
    assert info['new_cells'] > 0 and reward == pytest.approx(expected)
