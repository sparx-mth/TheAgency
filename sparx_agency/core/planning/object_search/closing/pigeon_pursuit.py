"""How the PIGEON closing moves: to a goal point of the object memory, to a viewpoint, round to face an object.

PIGEON hands every goal to a learned point-goal policy that walks at it and
is stopped by the planner when the goal is near. This repository walks on
its own planners instead -- the scope of the port is perception and the
terminal rules, not locomotion -- so a goal becomes a route the way every
other goal of the method does:

* **To a target point** (:meth:`GoalWalk.to_target`). The goal lies on the
  object, where nothing can stand. The legacy closing's standoff selection
  (``target_path.TargetApproachPath``) is reused as it is, with PIGEON's
  stop distance as its terminal radius: a standing cell of the observed map
  near the goal, reached by the default planner or the retry planner. When
  no standing cell has a route, or the one reached still leaves the goal
  beyond the stop distance, the agent steps straight at the goal over floor
  it has observed free -- what the point-goal policy would do -- for as long
  as that is possible.
* **To a viewpoint** (:meth:`GoalWalk.to_viewpoint`). A viewpoint is a
  standing cell already; the route ends on it exactly.
* **Facing** (:meth:`GoalWalk.face`). At a viewpoint the agent turns until
  the object's centre is within PIGEON's alignment angle.

The standing-floor rules are the legacy closing's own functions, borrowed
rather than copied (:class:`ApproachTarget`), so the two closings cannot
disagree on where an agent may stand.

Standard library plus the method's own types; Python 3.8 syntax.
"""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Optional

from sparx_agency.core.common.types import Pose2D, normalize_angle
from sparx_agency.core.planning.object_search.closing.pigeon_settings import PigeonClosingSettings
from sparx_agency.core.planning.object_search.closing.target_closing import TargetClosing
from sparx_agency.core.planning.object_search.closing.target_path import TargetApproachPath
from sparx_agency.core.planning.objnav.types.command import NavigationCommand

#: The route kind the policy files a closing's walk under (``RPTSearchPolicy._navigate``).
ROUTE_KIND = "target_closing"


class ApproachTarget:
    """What ``TargetApproachPath`` asks of its owner: a point, the standing floor, the planners, a few counters."""

    # The legacy closing's rules, the same functions: they read ``self.policy`` and ``self._standing`` only.
    standing_floor = TargetClosing.standing_floor
    standing_planners = TargetClosing.standing_planners

    def __init__(self, policy, stop_distance_m: float) -> None:
        self.policy = policy
        # The standoff ring is drawn inside the stop distance; the legacy stop criterion plays no part here.
        self.settings = replace(policy.settings.target_closing, terminal_distance_m=float(stop_distance_m),
                                stop_within_m=0.0)
        self.xyz = None
        self._standing = None
        self.standoffs_revoked = self.stale_standoffs_kept = self.back_arc_standoffs = 0
        self.widened_standoffs = self.retry_standoffs = self.standoff_detours = self.far_side_standoffs = 0


class GoalWalk:
    """Motion commands toward the closing's goal in force."""

    def __init__(self, policy, settings: PigeonClosingSettings) -> None:
        self.policy, self.settings = policy, settings
        self.target = ApproachTarget(policy, settings.stop_distance_m)
        self.path = TargetApproachPath(policy)
        self.blocked = 0                  # refused forward steps since the goal in force was taken
        self.direct_steps = 0             # straight steps at a goal, over this episode

    def reset(self) -> None:
        """Forget the standoff and the refused steps: the goal changed."""
        self.path = TargetApproachPath(self.policy)
        self.blocked = 0

    def to_target(self, obs, world, goal_xy, distance: float) -> Optional[NavigationCommand]:
        """One action toward a goal point on an object, or None when the agent cannot get nearer."""
        self.target.xyz = (float(goal_xy[0]), float(goal_xy[1]), float(obs.pose.z))
        command = self.path.command(self.target, obs, world)
        if command is None and self.path.deferred is not None:
            command = self.path.take_deferred(self.target, obs, world)    # a long way round beats no way
        if command is not None and not self.path.arrived:
            return command
        return self._straight(obs, world, goal_xy, distance)

    def _straight(self, obs, world, goal_xy, distance: float) -> Optional[NavigationCommand]:
        """A turn toward the goal, or one forward step at it over observed free floor; None when neither is left."""
        s, p = self.settings, self.policy
        if distance > s.stop_distance_m + s.final_reach_m or self.blocked >= s.max_blocked_steps:
            return None
        actions = p.episode.action_spec
        bearing = math.atan2(float(goal_xy[1]) - obs.pose.y, float(goal_xy[0]) - obs.pose.x)
        if abs(normalize_angle(bearing - obs.pose.yaw)) > actions.turn_angle_rad + 1e-6:
            return NavigationCommand.hold(final_yaw=bearing, info={"kind": "target_face_goal"})
        start = Pose2D(float(obs.pose.x), float(obs.pose.y), float(obs.pose.yaw))
        step = actions.forward_step_m
        end = Pose2D(start.x + step * math.cos(start.yaw), start.y + step * math.sin(start.yaw))
        gx, gy = world.world_to_grid(end.x, end.y)
        if (not world.in_bounds(gx, gy) or world.grid[gy, gx] != world.values.free
                or p.planner.path_collides(world, [start, end], passable_start=start)):
            return None
        self.direct_steps += 1
        # The converter arrives within a step of a goal: aim two steps along the heading to take one.
        ahead = (start.x + 2.0 * step * math.cos(start.yaw), start.y + 2.0 * step * math.sin(start.yaw))
        return NavigationCommand.follow([(start.x, start.y), ahead], info={"kind": "target_direct_step"})

    def to_viewpoint(self, obs, world, xy) -> Optional[NavigationCommand]:
        """One action along a route that ends on the viewpoint's own cell, or None when no planner has one."""
        if self.blocked >= self.settings.max_blocked_steps:
            return None
        goal = (float(xy[0]), float(xy[1]))
        for planner, _standoff in self.target.standing_planners():
            command = self.policy._navigate(obs, world, goal, ROUTE_KIND, planner=planner, exact_goal=True)
            if command is not None:
                return command
        return None

    def face(self, obs, xy, tolerance_rad: float) -> Optional[NavigationCommand]:
        """A turn toward ``xy``, or None when the agent already faces it to within ``tolerance_rad``."""
        bearing = math.atan2(float(xy[1]) - obs.pose.y, float(xy[0]) - obs.pose.x)
        if abs(normalize_angle(bearing - obs.pose.yaw)) <= float(tolerance_rad):
            return None
        return NavigationCommand.hold(final_yaw=bearing, info={"kind": "target_face_object"})
