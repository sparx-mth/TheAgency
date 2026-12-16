"""Action receipts and bounded alternative views for the MP3D ASCENT approach."""
from __future__ import annotations

import math

from sparx_agency.core.common.types import normalize_angle
from sparx_agency.core.planning.object_search.closing.local_view import LocalView
from sparx_agency.core.planning.objnav.camera_geometry import world_T_camera_optical
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction


class ApproachMotion:
    no_route_limit = 2
    blocked_limit = 3
    in_place_limit = 8  # a full reversal needs six 30-degree turns; allow two camera actions too

    def __init__(self):
        self.offered = self.forward = None
        self.no_routes = self.blocks = self.in_place = 0
        self.last_action = None
        self.refused = False

    def offer(self, obs, track_id, distance, goal_xy, terminal_xy, command, turn_rad):
        self.offered = None
        self.no_routes = self.no_routes + 1 if command is None else 0
        if command is None or not (command.waypoints or command.actions):
            return
        bearing = math.atan2(goal_xy[1] - obs.pose.y, goal_xy[0] - obs.pose.x)
        if abs(normalize_angle(bearing - obs.pose.yaw)) <= turn_rad + 1e-6:
            self.offered = (obs.step, track_id, distance, terminal_xy)

    def emitted(self, action: DiscreteAction):
        self.last_action = action
        self.forward = self.offered if action == DiscreteAction.MOVE_FORWARD else None
        self.in_place = 0 if action == DiscreteAction.MOVE_FORWARD else self.in_place + 1
        self.offered, self.refused = None, False

    def blocked(self):
        self.refused = True
        self.blocks += 1

    def arrived(self):
        if self.last_action == DiscreteAction.MOVE_FORWARD and not self.refused:
            self.blocks = 0

    def stalled(self, step, track_id, distance, camera_xy, near, delta):
        if self.forward is None:
            return False
        before, key, prior_m, terminal_xy = self.forward
        return (before == step - 1 and key == track_id and prior_m < near and distance < near
                and abs(prior_m - math.dist(terminal_xy, camera_xy)) < delta)

    def exhaustion(self):
        if self.no_routes >= self.no_route_limit:
            return "no_route"
        if self.blocks >= self.blocked_limit:
            return "forward_blocked"
        if self.in_place >= self.in_place_limit:
            return "in_place"
        return None


class PursuitBudget:
    """Count closing actions across switches; leave room for one normal and one recovery turn sequence."""
    stationary_limit = 2 * ApproachMotion.in_place_limit
    relook_displacement_m = .5

    def __init__(self):
        """Initialize once per episode, not on a release. O(1)."""
        self.actions = self.stationary = 0
        self.last = self.origin = None

    def pause(self, step, xy, step_m, timeout, cooldown):
        """Yield after a long pursuit or repeated turns at one pose. O(1)."""
        if self.last is not None and step - self.last > cooldown:
            self.actions = self.stationary = 0
            self.last = self.origin = None
        if self.origin is None or math.dist(xy, self.origin) >= step_m / 2:
            self.origin, self.stationary = xy, 0
        if self.actions >= timeout:
            return 'timeouts'
        if self.stationary >= self.stationary_limit:
            return 'stationary_limit'
        return None

    def charge(self, step):
        """Charge the action actually emitted; a vetoed forward is not progress. O(1)."""
        self.last = step
        self.actions += 1
        self.stationary += 1


def box_bearing(obs, box):
    """Image centre ray expressed in world XY, including camera pitch (optical x is right)."""
    k = obs.camera.intrinsics
    u, v = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    ray = world_T_camera_optical(obs.pose, obs.camera)[:3, :3] @ ((u-k.cx)/k.fx, (v-k.cy)/k.fy, 1.)
    return math.atan2(ray[1], ray[0])


def alternative_view(closing, obs, world):
    """One short lateral route, reachable on this floor, with sight back to THIS candidate."""
    xy = obs.pose.x, obs.pose.y
    goal = closing.goal_xy
    yaw = math.atan2(goal[1] - xy[1], goal[0] - xy[0])
    points = [(xy[0] - offset * math.sin(yaw), xy[1] + offset * math.cos(yaw)) for offset in (.65, -.65, .9, -.9)]
    view = LocalView(obs, closing.floor, "target_alternate_view", max_walk=1.5, max_actions=8)
    view.choose(closing.walk.target, obs, world, points, lambda p: math.dist(p, xy) >= .3, focus=goal)
    return view
