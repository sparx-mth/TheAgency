"""DQN with one network shared by all drones: discovered map plus the drone's own pose."""
import random
from collections import deque
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sparx_agency.tasks.planning.slam_simulator.agents.base import SLAMAgent
from sparx_agency.tasks.planning.slam_simulator.constants import Action, TileType

MAP_SIZE = 44
State = Tuple[np.ndarray, np.ndarray]


class MapPoseQNetwork(nn.Module):
    """CNN over a ``MAP_SIZE`` square map, joined with (x, y, heading), to per-action values."""

    def __init__(self, num_actions: int = len(Action)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(), nn.Flatten())
        self.head = nn.Sequential(
            nn.Linear(128 * (MAP_SIZE // 4) ** 2 + 3, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, num_actions))

    def forward(self, maps: torch.Tensor, poses: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.features(maps), poses], dim=1))


def encode(obs: Dict[str, np.ndarray], drone: int) -> State:
    """Centre the map in a fixed square and normalise the drone's pose to [0, 1].

    Raises:
        ValueError: The map is larger than ``MAP_SIZE``; cropping would hide drones.
    """
    grid = obs['global_map']
    height, width = grid.shape
    if max(height, width) > MAP_SIZE:
        raise ValueError('map %dx%d exceeds the %d-cell network input' % (width, height, MAP_SIZE))
    top, left = (MAP_SIZE - height) // 2, (MAP_SIZE - width) // 2
    square = np.zeros((1, MAP_SIZE, MAP_SIZE), dtype=np.float32)
    square[0, top:top + height, left:left + width] = (grid + 1.0) / (max(TileType) + 1.0)
    x, y = obs['positions'][drone]
    pose = np.array([(x + left) / MAP_SIZE, (y + top) / MAP_SIZE, obs['facings'][drone] / 3.0], dtype=np.float32)
    return square, pose


class DQNAgent(SLAMAgent):
    """Epsilon-greedy DQN with replay and a target network.

    ``device`` defaults to the CPU because the GPU on our machines is normally in use.
    """

    def __init__(self, learning_rate: float = 1e-4, gamma: float = 0.99, epsilon: float = 1.0,
                 epsilon_end: float = 0.05, epsilon_decay: float = 0.995, buffer_size: int = 20000,
                 batch_size: int = 64, update_every: int = 4, target_every: int = 100,
                 device: str = 'cpu', seed: int = 0):
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.device = torch.device(device)
        self.gamma, self.batch_size = gamma, batch_size
        self.epsilon, self.epsilon_end, self.epsilon_decay = epsilon, epsilon_end, epsilon_decay
        self.update_every, self.target_every = update_every, target_every
        self.network = MapPoseQNetwork().to(self.device)
        self.target = MapPoseQNetwork().to(self.device)
        self.target.load_state_dict(self.network.state_dict())
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate)
        self.replay = deque(maxlen=buffer_size)
        self.steps = 0
        self.training = True

    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        actions = np.full(len(obs['active']), int(Action.STAY))
        greedy = []
        for i in np.flatnonzero(obs['active']):
            if self.training and self.rng.random() < self.epsilon:
                actions[i] = self.rng.randrange(len(Action))
            else:
                greedy.append(i)
        if greedy:
            maps, poses = self._batch([encode(obs, i) for i in greedy])
            with torch.no_grad():
                actions[greedy] = self.network(maps, poses).argmax(1).cpu().numpy()
        return actions

    def observe(self, obs, actions, rewards, next_obs, terminated: bool) -> None:
        """Store one transition per active drone and train on schedule.

        ``terminated`` must exclude time limits, which still have future value.
        """
        for i in np.flatnonzero(obs['active']):
            self.replay.append((encode(obs, i), int(actions[i]), float(rewards[i]),
                                encode(next_obs, i), float(terminated)))
        self.steps += 1
        if self.steps % self.update_every == 0 and len(self.replay) >= self.batch_size:
            self._train()
        if self.steps % self.target_every == 0:
            self.target.load_state_dict(self.network.state_dict())

    def end_episode(self) -> None:
        """Decay exploration once per training episode."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def _batch(self, states) -> Tuple[torch.Tensor, torch.Tensor]:
        maps, poses = zip(*states)
        return (torch.from_numpy(np.stack(maps)).to(self.device),
                torch.from_numpy(np.stack(poses)).to(self.device))

    def _train(self) -> None:
        states, actions, rewards, next_states, terminals = zip(*self.rng.sample(self.replay, self.batch_size))
        actions = torch.tensor(actions, device=self.device).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        terminals = torch.tensor(terminals, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            future = self.target(*self._batch(next_states)).max(1).values
        values = self.network(*self._batch(states)).gather(1, actions).squeeze(1)
        loss = F.mse_loss(values, rewards + (1 - terminals) * self.gamma * future)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
        self.optimizer.step()

    def save(self, path) -> None:
        torch.save(dict(network=self.network.state_dict(), optimizer=self.optimizer.state_dict(),
                        epsilon=self.epsilon, steps=self.steps), path)

    def load(self, path) -> None:
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.network.load_state_dict(state['network'])
        self.target.load_state_dict(state['network'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.epsilon, self.steps = state['epsilon'], state['steps']
