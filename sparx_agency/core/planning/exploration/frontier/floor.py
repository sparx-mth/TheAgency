from dataclasses import dataclass, field

import numpy as np


@dataclass
class Floor:
    free_since: np.ndarray
    tracks: dict = field(default_factory=dict)
    dead_faces: set = field(default_factory=set)
