import numpy as np
import pytest

pytest.importorskip('gymnasium')
pytest.importorskip('pygame')
torch = pytest.importorskip('torch')

from sparx_agency.tasks.planning.slam_simulator import SLAMEnv
from sparx_agency.tasks.planning.slam_simulator.agents.dqn_agent import MAP_SIZE, DQNAgent, encode
from sparx_agency.tasks.planning.slam_simulator.train_dqn import run_episode


def observation(size=10):
    return dict(global_map=np.zeros((size, size), dtype=np.int8), positions=np.array([[2, 3]]),
                facings=np.array([1]), active=np.array([1]))


def test_it_learns_which_action_is_rewarded():
    agent = DQNAgent(learning_rate=1e-3, batch_size=16, update_every=1, target_every=20)
    obs = observation()
    for step in range(120):
        agent.observe(obs, [step % 4], [1.0 if step % 4 == 2 else 0.0], obs, True)
    agent.training = False
    assert agent.act(obs).tolist() == [2]


def test_exploration_decays_only_with_training_episodes(tmp_path):
    env = SLAMEnv(width=10, height=10, num_agents=2, max_steps=20)
    agent = DQNAgent(batch_size=8)
    run_episode(env, agent)
    assert agent.epsilon == 1.0 and not agent.replay
    run_episode(env, agent, learn=True)
    assert agent.epsilon < 1.0 and len(agent.replay) == 40
    agent.save(tmp_path / 'model.pt')
    copy = DQNAgent(seed=5)
    copy.load(tmp_path / 'model.pt')
    assert copy.epsilon == agent.epsilon
    copy.training = agent.training = False
    assert copy.act(observation()).tolist() == agent.act(observation()).tolist()


def test_a_map_too_large_for_the_network_is_refused():
    with pytest.raises(ValueError, match='exceeds'):
        encode(observation(MAP_SIZE + 1), 0)
