"""Goals the PIGEON closing has given up, and how it notices that it is getting nowhere.

Two small pieces of PIGEON's planner that outlive any one goal:

* :class:`GoalBans` -- a goal the agent could not reach is banned, and no
  goal within 0.5 m of a banned point is taken again for the rest of the
  episode (``planner/random_frontier_planner.py``, ``_ban_point`` and
  ``is_banned``).
* :class:`GoalProgress` -- the geometric stagnation test
  (``planner/vlm_object_planner.py``, ``_update_goal_history`` and
  ``_maybe_rethink_current_goal`` with ``_rethink_goal_type = "geometric"``):
  every 30 steps spent on one goal, the agent's position is compared with
  the positions it held on that goal 50 or more steps earlier; within 0.2 m
  of one of them it has gone round in a circle or stood still, and the goal
  is given up. A goal that moved more than 0.5 m is a new goal and the count
  starts again.

Standard library only; Python 3.8 syntax.
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any, Dict, List, Optional, Tuple

from sparx_agency.core.planning.object_search.closing.pigeon_settings import PigeonClosingSettings

Xy = Tuple[float, float]


class GoalBans:
    """The points and regions given up on this episode.

    Two kinds, as upstream keeps them (``_banned_points`` and
    ``_tmp_ban_list``; ``planner/vlm_fusion_bev_planner.py`` lines 388-425):
    a *point* ban refuses goals within ``radius_m`` (0.5 m) of a goal that
    could not be reached; a *region* ban refuses goals within
    ``region_radius_m`` (3.0 m) of a goal the agent stagnated near and the
    vision-language model judged not worth it. Neither is ever lifted
    within an episode here (upstream lifts region bans only in its stair
    strategy, which is not ported).
    """

    def __init__(self, radius_m: float, region_radius_m: float = 0.0) -> None:
        self.radius_m = float(radius_m)
        self.region_radius_m = float(region_radius_m)
        self.points: List[Dict[str, Any]] = []
        self.regions: List[Dict[str, Any]] = []

    @staticmethod
    def _within(xy, bans: List[Dict[str, Any]], radius_m: float) -> bool:
        x, y = float(xy[0]), float(xy[1])
        return any(math.hypot(x - ban["xy"][0], y - ban["xy"][1]) < radius_m for ban in bans)

    def in_region(self, xy) -> bool:
        """Whether ``xy`` lies inside a banned region."""
        return self._within(xy, self.regions, self.region_radius_m)

    def is_banned(self, xy) -> bool:
        """Whether ``xy`` lies within the ban radius of a point given up, or inside a banned region."""
        return self._within(xy, self.points, self.radius_m) or self.in_region(xy)

    def ban(self, xy, reason: str, step: int) -> bool:
        """Give the point ``xy`` up; False when it already lies inside an earlier ban of either kind."""
        if self.is_banned(xy):
            return False
        self.points.append({"xy": (float(xy[0]), float(xy[1])), "reason": str(reason), "step": int(step)})
        return True

    def ban_region(self, xy, reason: str, step: int) -> bool:
        """Ban the region round ``xy``; False when it already lies inside a banned region."""
        if self.in_region(xy):
            return False
        self.regions.append({"xy": (float(xy[0]), float(xy[1])), "reason": str(reason), "step": int(step)})
        return True

    def diagnostics(self) -> List[Dict[str, Any]]:
        return ([{"xy": [round(v, 2) for v in ban["xy"]], "reason": ban["reason"], "step": ban["step"],
                  "radius_m": self.radius_m} for ban in self.points]
                + [{"xy": [round(v, 2) for v in ban["xy"]], "reason": ban["reason"], "step": ban["step"],
                    "radius_m": self.region_radius_m, "region": True} for ban in self.regions])


class GoalProgress:
    """Whether the walk to the goal in force is going anywhere (see the module docstring)."""

    def __init__(self, settings: PigeonClosingSettings) -> None:
        self.settings = settings
        self.goal: Optional[Xy] = None
        self.steps = 0
        self.trail: deque = deque(maxlen=settings.stagnation_memory)

    def reset(self) -> None:
        self.goal, self.steps = None, 0
        self.trail.clear()

    def stagnant(self, xy, goal) -> bool:
        """Note one step at ``xy`` toward ``goal``; True on the step the walk is found to be going nowhere."""
        s = self.settings
        here = (float(xy[0]), float(xy[1]))
        goal = (float(goal[0]), float(goal[1]))
        if self.goal is None or math.dist(self.goal, goal) > s.new_goal_m:
            self.goal, self.steps = goal, 0
            self.trail.clear()
            self.trail.append(here)
            return False
        self.trail.append(here)
        self.steps += 1
        if self.steps % s.stagnation_interval:
            return False
        # The trail's last entry is this step: the positions held ``stagnation_window`` or more steps ago precede it by that many.
        earlier = list(self.trail)[:max(0, len(self.trail) - 1 - s.stagnation_window)]
        return any(math.dist(here, old) < s.stagnation_radius_m for old in earlier)


