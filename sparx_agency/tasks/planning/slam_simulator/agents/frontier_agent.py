"""Coordinated frontier exploration, the classical baseline.

Each drone walks to its nearest unclaimed frontier (a known walkable cell beside an
unknown one) and faces the unknown. It plans on the discovered map alone; the original
version also read the simulator's reachable mask, which no real explorer has.
"""
from collections import deque
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from sparx_agency.tasks.planning.slam_simulator.agents.base import SLAMAgent
from sparx_agency.tasks.planning.slam_simulator.constants import (
    Action, DIRECTIONS, DIRECTION_DELTAS, TileType)

Cell = Tuple[int, int]
DELTAS = [DIRECTION_DELTAS[name] for name in DIRECTIONS]
WALKABLE = (TileType.FREE_SPACE, TileType.ENTRY_POINT, TileType.DOOR_OPEN, TileType.WINDOW)


class FrontierAgent(SLAMAgent):
    """Nearest-frontier exploration with one goal per drone.

    Args:
        max_wait: Steps to wait for a blocking drone before planning around it.
        seed: Seed for the wandering of drones that have nothing to explore.
    """

    def __init__(self, max_wait: int = 3, seed: Optional[int] = None):
        self.max_wait = max_wait
        self.rng = np.random.default_rng(seed)
        self.waits: Dict[int, int] = {}

    def reset(self) -> None:
        self.waits = {}

    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        grid = obs['global_map']
        cells: List[Cell] = [(int(x), int(y)) for x, y in obs['positions']]
        actions = np.full(len(cells), int(Action.STAY))
        claimed: Set[Cell] = set()
        for i, start in enumerate(cells):
            if not obs['active'][i]:
                continue
            facing = int(obs['facings'][i])
            others = {cell for j, cell in enumerate(cells) if j != i}
            detour = self.waits.get(i, 0) >= self.max_wait
            path = nearest_frontier(grid, start, claimed, others if detour else set())
            if path is None:
                # Parking here could block a doorway another drone needs.
                actions[i] = self._wander(grid, start, facing, others)
                continue
            claimed.add(path[-1])
            if len(path) == 1:
                actions[i] = turn_towards(facing, unknown_heading(grid, start))
                continue
            heading = DELTAS.index((path[1][0] - start[0], path[1][1] - start[1]))
            if heading != facing:
                actions[i] = turn_towards(facing, heading)
            elif path[1] in others:
                self.waits[i] = self.waits.get(i, 0) + 1
            else:
                self.waits[i] = 0
                actions[i] = Action.FORWARD
        return actions

    def _wander(self, grid: np.ndarray, start: Cell, facing: int, others: Set[Cell]) -> int:
        ahead = (start[0] + DELTAS[facing][0], start[1] + DELTAS[facing][1])
        height, width = grid.shape
        clear = (0 <= ahead[0] < width and 0 <= ahead[1] < height
                 and grid[ahead[1], ahead[0]] in WALKABLE and ahead not in others)
        if clear and self.rng.random() < 0.7:
            return int(Action.FORWARD)
        return int(self.rng.choice([Action.TURN_LEFT, Action.TURN_RIGHT]))


def unknown_heading(grid: np.ndarray, cell: Cell) -> Optional[int]:
    """Index of a direction whose adjacent cell is unknown, or None."""
    height, width = grid.shape
    for heading, (dx, dy) in enumerate(DELTAS):
        x, y = cell[0] + dx, cell[1] + dy
        if 0 <= x < width and 0 <= y < height and grid[y, x] == TileType.UNKNOWN:
            return heading
    return None


def nearest_frontier(grid: np.ndarray, start: Cell, claimed: Set[Cell],
                     blocked: Set[Cell] = frozenset()) -> Optional[List[Cell]]:
    """Shortest known-walkable path from ``start`` to an unclaimed frontier, inclusive.

    O(cells). ``blocked`` cells are impassable. Returns None when no unclaimed frontier can be reached.
    """
    height, width = grid.shape
    parent: Dict[Cell, Optional[Cell]] = {start: None}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        if cell not in claimed and unknown_heading(grid, cell) is not None:
            path = [cell]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            return path[::-1]
        for dx, dy in DELTAS:
            nxt = (cell[0] + dx, cell[1] + dy)
            if (0 <= nxt[0] < width and 0 <= nxt[1] < height and nxt not in parent
                    and nxt not in blocked
                    and grid[nxt[1], nxt[0]] in WALKABLE):
                parent[nxt] = cell
                queue.append(nxt)
    return None


def turn_towards(facing: int, heading: int) -> int:
    """One turn along the shorter way round, or STAY when already aligned."""
    if facing == heading:
        return int(Action.STAY)
    return int(Action.TURN_LEFT if (facing - heading) % 4 == 1 else Action.TURN_RIGHT)
