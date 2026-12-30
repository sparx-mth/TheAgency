"""Splits the fleet between frontier and random exploration."""
from typing import Dict, Optional

import numpy as np

from sparx_agency.tasks.planning.slam_simulator.agents.base import SLAMAgent
from sparx_agency.tasks.planning.slam_simulator.agents.frontier_agent import FrontierAgent
from sparx_agency.tasks.planning.slam_simulator.agents.random_agent import RandomAgent


class HybridAgent(SLAMAgent):
    """The first ``frontier_ratio`` of the drones follow frontiers, the rest walk randomly."""

    def __init__(self, frontier_ratio: float = 0.5, seed: Optional[int] = None):
        if not 0.0 <= frontier_ratio <= 1.0:
            raise ValueError('frontier_ratio must be in [0, 1], got %r' % (frontier_ratio,))
        self.frontier_ratio = frontier_ratio
        self.frontier = FrontierAgent(seed=seed)
        self.random = RandomAgent(seed=seed)

    def reset(self) -> None:
        self.frontier.reset()

    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        actions = self.random.act(obs)
        count = int(len(actions) * self.frontier_ratio)
        lead = dict(obs, **{key: obs[key][:count] for key in ('positions', 'facings', 'active')})
        actions[:count] = self.frontier.act(lead)
        return actions
