from dataclasses import dataclass

import numpy as np

from .node import FrontierNode


@dataclass
class Track:
    birth: FrontierNode           # its rows/cols also define the evidence denominator
    faces: frozenset
    adjacent: np.ndarray
    strip: np.ndarray
    strip_faces: frozenset
    member_centres: tuple
    born: int
    last_faces: frozenset = frozenset()
    retired: int = -1
    reason: str = ""
