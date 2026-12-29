"""Forward-biased random walk, the lower baseline."""
from typing import Dict, Optional

import numpy as np

from sparx_agency.tasks.planning.slam_simulator.agents.base import SLAMAgent
from sparx_agency.tasks.planning.slam_simulator.constants import Action


class RandomAgent(SLAMAgent):
    """Moves forward with probability ``forward_bias``, otherwise turns or stays."""

    def __init__(self, forward_bias: float = 0.6, seed: Optional[int] = None):
        self.forward_bias = forward_bias
        self.rng = np.random.default_rng(seed)

    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        n = len(obs['active'])
        other = self.rng.choice([Action.TURN_LEFT, Action.TURN_RIGHT, Action.STAY], size=n)
        actions = np.where(self.rng.random(n) < self.forward_bias, int(Action.FORWARD), other)
        return np.where(obs['active'] == 1, actions, int(Action.STAY))
