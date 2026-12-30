"""Coverage-gain reward for multi-drone exploration."""
from itertools import combinations
from typing import Any, Dict, Tuple

import gymnasium as gym
import numpy as np


class CoverageRewardWrapper(gym.Wrapper):
    """Replaces the team reward with a normalised coverage objective.

    ``alpha * new / reachable - beta - lambda_ * redundant_fraction + delta * dispersion
    - gamma * any_collision + r_finish * finished``

    Dispersion is the mean pairwise distance beyond ``min_spacing`` cells. The original
    draft also divided its default ``alpha`` by the map size, normalising twice and making
    discovery worth almost nothing; here ``alpha`` is the reward for discovering the whole map.
    """

    def __init__(self, env: gym.Env, alpha: float = 10.0, beta: float = 0.02, lambda_: float = 0.3,
                 delta: float = 0.02, gamma: float = 1.0, r_finish: float = 10.0, min_spacing: float = 5.0):
        super().__init__(env)
        self.alpha, self.beta, self.lambda_, self.delta = alpha, beta, lambda_, delta
        self.gamma, self.r_finish, self.min_spacing = gamma, r_finish, min_spacing

    def step(self, action) -> Tuple[Any, float, bool, bool, Dict]:
        obs, _, terminated, truncated, info = self.env.step(action)
        seen = info['new_cells'] + info['redundant_cells']
        cells = [np.asarray(p, dtype=float) for p, on in zip(obs['positions'], obs['active']) if on]
        gaps = [max(0.0, np.linalg.norm(a - b) - self.min_spacing) for a, b in combinations(cells, 2)]
        reward = (self.alpha * info['new_cells'] / max(1, info['total_reachable'])
                  - self.beta
                  - self.lambda_ * (info['redundant_cells'] / seen if seen else 0.0)
                  + self.delta * (float(np.mean(gaps)) if gaps else 0.0)
                  - self.gamma * bool(np.any(info['collided']))
                  + self.r_finish * terminated)
        return obs, float(reward), terminated, truncated, info
