"""Interface shared by every SLAMEnv agent."""
from abc import ABC, abstractmethod
from typing import Dict

import numpy as np


class SLAMAgent(ABC):
    """Chooses one action per drone from the public observation only."""

    def reset(self) -> None:
        """Clear per-episode state."""

    @abstractmethod
    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        """Return an ``Action`` value for every drone, shaped ``(num_agents,)``."""
