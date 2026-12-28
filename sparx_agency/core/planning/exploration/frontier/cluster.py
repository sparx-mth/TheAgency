"""Boundary cells extracted from a single occupancy grid."""
from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class FrontierCluster:
    """One unscanned boundary, with the cells it is made of.

    Attributes:
        size: How many frontier cells the cluster holds.
        cell: ``(gx, gy)`` of the goal that stands for the cluster: its
            member cell nearest the centroid, snapped onto the passable
            graph -- the cell a planner will accept as a goal.
        rows: Row index of every member cell.
        cols: Column index of every member cell, same order. Kept so a
            caller can ask which room the cluster lies in by the same
            majority vote ``room_stats.count_frontier_clusters`` uses,
            without extracting the frontier a second time.
    """

    size: int
    cell: Tuple[int, int]
    rows: np.ndarray
    cols: np.ndarray
