"""Train the shared-network DQN, or compare it with the classical baselines.

    python -m sparx_agency.tasks.planning.slam_simulator.train_dqn train --output runs/slam_dqn
    python -m sparx_agency.tasks.planning.slam_simulator.train_dqn compare --model runs/slam_dqn/best.pt
"""
import argparse
import csv
from pathlib import Path
from typing import Dict

import numpy as np

from sparx_agency.tasks.planning.slam_simulator import SLAMEnv
from sparx_agency.tasks.planning.slam_simulator.agents import (
    FrontierAgent, HybridAgent, RandomAgent, SLAMAgent)
from sparx_agency.tasks.planning.slam_simulator.agents.dqn_agent import DQNAgent

MAPS = Path(__file__).resolve().parent / 'maps'


def run_episode(env: SLAMEnv, agent: SLAMAgent, learn: bool = False) -> Dict[str, float]:
    """Play one episode, training a DQN when ``learn``. Returns reward, steps and progress."""
    obs, info = env.reset()
    agent.reset()
    total, done = 0.0, False
    while not done:
        actions = agent.act(obs)
        next_obs, reward, terminated, truncated, info = env.step(actions)
        if learn:
            agent.observe(obs, actions, info['agent_rewards'], next_obs, terminated)
        if env.render_mode == 'human':
            env.render()
        obs, total, done = next_obs, total + reward, terminated or truncated
    if learn:
        agent.end_episode()
    return dict(reward=total, steps=info['step'], progress=info['progress'])


def evaluate(env: SLAMEnv, agent: SLAMAgent, episodes: int) -> Dict[str, float]:
    """Mean episode results, without exploration noise for a DQN."""
    was_training = getattr(agent, 'training', None)
    if was_training is not None:
        agent.training = False
    rows = [run_episode(env, agent) for _ in range(episodes)]
    if was_training is not None:
        agent.training = was_training
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def train(args) -> None:
    """Train, logging every episode and keeping the model with the best test-map progress."""
    args.output.mkdir(parents=True, exist_ok=False)
    env, test_env = make_env(args, args.train_map), make_env(args, args.test_map)
    agent = DQNAgent(device=args.device, seed=args.seed)
    best = -1.0
    with (args.output / 'episodes.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, ['episode', 'split', 'reward', 'steps', 'progress', 'epsilon'])
        writer.writeheader()
        for episode in range(1, args.episodes + 1):
            writer.writerow(dict(run_episode(env, agent, learn=True), episode=episode, split='train',
                                 epsilon=agent.epsilon))
            if episode % args.eval_every and episode != args.episodes:
                continue
            result = evaluate(test_env, agent, 1)
            writer.writerow(dict(result, episode=episode, split='test', epsilon=0.0))
            handle.flush()
            print('episode %d test progress %.1f%%' % (episode, 100 * result['progress']), flush=True)
            if result['progress'] > best:
                best = result['progress']
                agent.save(args.output / 'best.pt')
    agent.save(args.output / 'final.pt')


def compare(args) -> None:
    """Print the baselines, and the DQN when ``--model`` is given, on the test map."""
    agents = {'random': RandomAgent(seed=args.seed), 'hybrid': HybridAgent(seed=args.seed),
              'frontier': FrontierAgent(seed=args.seed)}
    if args.model:
        agents['dqn'] = DQNAgent(device=args.device)
        agents['dqn'].load(args.model)
    env = make_env(args, args.test_map)
    for name, agent in agents.items():
        row = evaluate(env, agent, args.episodes)
        print('%-9s progress %5.1f%%  steps %6.1f  reward %7.2f'
              % (name, 100 * row['progress'], row['steps'], row['reward']))


def make_env(args, map_path: Path) -> SLAMEnv:
    return SLAMEnv(num_agents=args.agents, max_steps=args.max_steps, map_path=str(map_path),
                   render_mode='human' if args.render else None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    for name, episodes in (('train', 10000), ('compare', 10)):
        sub = commands.add_parser(name)
        sub.add_argument('--episodes', type=int, default=episodes)
        sub.add_argument('--agents', type=int, default=3)
        sub.add_argument('--max-steps', type=int, default=1000)
        sub.add_argument('--test-map', type=Path, default=MAPS / 'house_19x11.txt')
        sub.add_argument('--device', default='cpu')
        sub.add_argument('--seed', type=int, default=0)
        sub.add_argument('--render', action='store_true')
    commands.choices['train'].add_argument('--train-map', type=Path, default=MAPS / 'house_32x32.txt')
    commands.choices['train'].add_argument('--output', type=Path, required=True)
    commands.choices['train'].add_argument('--eval-every', type=int, default=20)
    commands.choices['compare'].add_argument('--model', type=Path)
    args = parser.parse_args()
    dict(train=train, compare=compare)[args.command](args)


if __name__ == '__main__':
    main()
