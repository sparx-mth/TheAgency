"""Committed ground-robot connector lifecycle driven only by measured RGB-D/pose."""
from __future__ import annotations

from collections import deque
import math

from sparx_agency.core.planning.object_search.multifloor.heading_commitment import HeadingCommitment
from sparx_agency.core.planning.objnav.types.command import NavigationCommand


#: Actions without XY progress before a traversal is given up as stalled (one full scan, 12 turns, and margin).
STALL_ACTIONS = 30


def source_trace(coordinator, current):
    """The same stable approach tail is reserved and subsequently available for retreat."""
    approach = []
    for point in reversed(coordinator.source_trail):
        approach.append(point)
        if math.dist(point[:2], current[:2]) >= coordinator.params.exit_distance_m + .5:
            break
    trace = list(reversed(approach))
    if not trace or trace[-1] != current:
        trace.append(current)
    return trace


class StairTraversal:
    """Keep connector/direction/trace until destination exit or a verified retreat.

    A height threshold is neither an arrival nor a retreat-completion test.
    Small landings and stationary turns cannot settle the transaction. Exhausted
    recovery explicitly halts; it never relabels a robot on stairs as searching.
    """

    def __init__(self, coordinator, obs, *, first_floor=False):
        self.coordinator = coordinator
        self.first_floor = first_floor
        self.policy, self.terrain, self.params = coordinator.policy, coordinator.terrain, coordinator.params
        self.portal = coordinator.active
        self.direction = self.portal["direction"]
        self.source_floor = coordinator.floor_id
        self.source_height = self.policy.mapping.atlas.elevation_m
        current = (obs.pose.x, obs.pose.y, obs.pose.z)
        self.trace = source_trace(coordinator, current)
        self.visual = getattr(coordinator, "visual_control", False)
        self.failed_sweeps = 0
        self.stable_height = self.params.stable_height_m
        if self.visual:
            self.stable_height = min(self.stable_height, self.policy.settings.visual_multifloor.recovery.plateau_m)
            self.terrain.strict_support = True
            if not self.terrain.traversing:
                self.terrain.traversing = True
                self.terrain._rasterize(obs.pose)
        self.source_xyz = self.trace[0]
        self.started_step = self.last_progress_step = obs.step
        self.phase = "TRAVERSE"
        self.samples = deque(maxlen=self.params.stable_samples)
        self.last_height_change = current
        self.previous = current
        self.best_rise_m = 0.0
        self.retreat_path = None
        self.retreat_step = None
        self.retreat_index = 0
        self.surface_goal = None
        self.path = []
        self.scans = self.failures = 0
        self.close_support = False
        self.arrival_allowed = False
        self.completion_reason = None
        self.destination_height_m = None
        self.guide_index = 0
        self.pursuing = False                   # following the guide itself: its points are off the support graph
        self.exit_height = None                 # the destination plateau's height once confirmed: walk off the flight
        self.heading = HeadingCommitment(self.policy.episode.action_spec.turn_angle_rad)
        self.policy.mapping.atlas.begin_transition(obs.pose)

    def observe(self, obs):
        xyz = (obs.pose.x, obs.pose.y, obs.pose.z)
        moved = math.dist(xyz[:2], self.previous[:2]) > 0.04
        if moved:
            self.trace.append(xyz)
            self.samples.append(xyz)
            self.last_progress_step = obs.step
        if abs(xyz[2] - self.previous[2]) > 0.04:
            self.last_height_change = xyz
        self.previous = xyz
        self.best_rise_m = max(self.best_rise_m, self.direction * (xyz[2] - self.source_height))
        flat = (len(self.samples) == self.params.stable_samples
                and max(p[2] for p in self.samples) - min(p[2] for p in self.samples) <= self.stable_height
                and math.dist(self.samples[0][:2], self.samples[-1][:2]) >= self.params.stable_distance_m)
        area = self.terrain.plateau_area(obs.pose)
        supported = flat and area >= self.params.min_floor_area_m2
        if self.visual:
            supported = supported and self.terrain.measured_plateau(obs.pose)
        exited = (math.dist(xyz[:2], self.last_height_change[:2]) >= self.params.exit_distance_m
                  and self.terrain.stair_distance(obs.pose) >= self.params.exit_distance_m / 2)
        self.arrival_allowed = False
        if self.phase == "SAFE_HALT":
            return
        if self.retreat_path is not None:
            source = abs(xyz[2] - self.source_height) <= self.stable_height
            near_entry = math.dist(xyz[:2], self.source_xyz[:2]) <= 0.45
            # Returning merely inside departure_m (or floor_match_m) is unsafe.
            self.arrival_allowed = supported and source and near_entry and exited
            if self.arrival_allowed:
                self.completion_reason = "source_platform_and_entry_verified"
            return
        expected = self.portal.get("destination")
        atlas = self.policy.mapping.atlas
        if self.first_floor:
            # The first verified floor may be just one riser from the spawn tread.
            destination = self.direction * (xyz[2] - self.source_height) >= -self.params.stable_height_m
        elif expected is not None:
            destination = abs(xyz[2] - atlas.floors[expected].elevation_m) <= self.params.floor_match_m
        else:
            destination = self.direction * (xyz[2] - self.source_height) >= self.params.min_floor_separation_m
            if self.visual and destination:
                mean = sum(p[2] for p in self.samples) / len(self.samples) if flat else xyz[2]
                destination = all(min(abs(f.elevation_m - xyz[2]), abs(f.elevation_m - mean))
                                  >= self.params.min_floor_separation_m for f in atlas._eligible())
        avoid = self.portal.get("avoid_floors") or ()
        if destination and any(abs(xyz[2] - atlas.floors[f].elevation_m) <= self.params.floor_match_m
                               for f in avoid if f in atlas.floors):
            destination = False             # a floor this traversal must not end on (the spawn switch's: all it left)
        if (self.visual and supported and destination and any(c["direction"] == self.direction
                for c in self.terrain.candidates) and not self.terrain.exit_path(obs.pose) and not exited):
            self.exit_height = None
            destination = False
        if supported and destination:
            self.phase = "CONFIRM_DESTINATION"
            self.destination_height_m = xyz[2]
            self.exit_height = xyz[2]
            self.arrival_allowed = exited
            if exited:
                self.completion_reason = "stable_platform_and_stair_exit"
        else:
            self.phase = "TRAVERSE"
            self.destination_height_m = None

    def begin_retreat(self, obs, reason):
        if self.retreat_path is not None:
            return
        self.retreat_path = list(reversed(self.trace))
        self.retreat_step = obs.step
        self.surface_goal = None
        self.phase = "RETREAT"
        if self.visual:
            self.heading.reset()
            self.terrain.return_trail = self.retreat_path
            self.samples.clear()
            self.scans = 0
        self.coordinator.events.append({"action": obs.step, "event": "retreat_started",
                                        "portal_id": self.portal["id"], "reason": reason})

    def plan(self, obs):
        elapsed = obs.step - self.started_step
        # Long enough for the in-place scan below to look all round (12 turns of 30 degrees) and then some: at a
        # switchback landing the next flight is behind the agent, and 18 actions retreated 00800/000040 from
        # 0.8 m under the storey before the scan had come round (2026-11-02).
        stalled = obs.step - self.last_progress_step >= STALL_ACTIONS
        if self.phase == "SAFE_HALT":
            return NavigationCommand.stop_here(info={"kind": self.phase, "reason": self.completion_reason,
                                                     "target_confirmed": False})
        if self.retreat_path is None and (self.failures >= self.params.max_failures
                                          or elapsed >= self.params.transition_actions or stalled):
            self.begin_retreat(obs, "timeout" if elapsed >= self.params.transition_actions else "blocked_or_stalled")
        if self.retreat_path is not None:
            if obs.step - self.retreat_step >= self.params.retreat_actions:
                self.phase = "SAFE_HALT"
                self.completion_reason = "retreat_budget_exhausted_on_unconfirmed_support"
                return self.plan(obs)
            path = self._retreat_route(obs)
        else:
            # On the destination's plateau, off the flight: on along it is through the storey when the stairwell
            # runs on (``StairTerrain.exit_path``).
            self.pursuing = False
            if self.exit_height is not None and abs(obs.pose.z - self.exit_height) > self.params.floor_match_m:
                self.exit_height = None
            # Latched, not per action: the level-walk test behind CONFIRM_DESTINATION lapses on a step taken on the
            # way off, and the flight route took 00820/000053 back down it twice (2026-11-03).
            if self.exit_height is not None:
                path = self.terrain.exit_path(obs.pose)     # none: look round on the plateau, never on down the flight
            else:
                path = self._surface_route(obs)
        choose = self.heading.chooser(path[-1]) if path else None
        straight = self.pursuing and self.retreat_path is None
        path = self.terrain.steering_path(obs.pose, path, self.policy.episode.action_spec, choose=choose,
                                          straight=straight)
        if path:
            self.path = path
            self.policy._route, self.policy._goal = path, tuple(path[-1][:2])
            self.policy.last_world = self.terrain.world
            self.scans = 0
            self.failed_sweeps = 0
            return NavigationCommand.follow(path, info={"kind": self.phase, "portal": self.portal["id"]})
        self.scans += 1
        if self.scans >= 6:
            # Latch the deeper inspection; never alternate 30/60 on scan count.
            self.close_support = True
        if self.scans >= 12:
            self.failures += 1
            self.failed_sweeps += 1
            self.scans = 0
            self.heading.reset()                # a full round seen: the headings ruled out here get one more look
        return NavigationCommand.hold(final_yaw=obs.pose.yaw + self.policy.episode.action_spec.turn_angle_rad,
                                      info={"kind": self.phase, "portal": self.portal["id"],
                                            "reason": "acquire connected tread support"})

    def _surface_route(self, obs):
        self.pursuing = False
        goal = self.surface_goal
        if goal is not None and not self.visual:
            arrived = math.dist((obs.pose.x, obs.pose.y), goal[:2]) <= 0.35 and abs(obs.pose.z - goal[2]) <= 0.35
            x, y = self.terrain.world.world_to_grid(*goal[:2])
            if not arrived and self.terrain.world.in_bounds(x, y) and abs(self.terrain.heights[y, x] - goal[2]) <= self.params.max_step_m:
                path = self.terrain.path((x, y))
                if path:
                    return path
        guide = self.portal["path"]
        xyz = (obs.pose.x, obs.pose.y, obs.pose.z)
        if guide:
            nearest = min(range(self.guide_index, len(guide)), key=lambda i: math.dist(xyz, guide[i]))
            if math.dist(xyz, guide[nearest]) < 0.5:
                self.guide_index = nearest
            # The safe route to the flight contains the lateral alignment that
            # a nearest-waypoint chord loses at a narrow tread entrance.
            ahead_points = guide[self.guide_index + 1:]
            if self.visual:
                ahead_points = self._guide_window(guide, self.guide_index)
            for point in reversed(ahead_points):
                if math.dist(xyz, point) < (.15 if self.visual else .5):
                    continue
                cell = self.terrain.world.world_to_grid(*point[:2])
                if not self.terrain.world.in_bounds(*cell):
                    continue
                x, y = cell
                if abs(self.terrain.heights[y, x] - point[2]) <= self.params.max_step_m:
                    path = self.terrain.path(cell)
                    if path:
                        self.surface_goal = path[-1]
                        return path
            ahead = next((point for point in guide[self.guide_index + 1:] if math.dist(xyz, point) >= 0.5), None)
            if ahead is not None and not self.visual:
                # No guide point is on the support graph this action -- the tread edges between come and go with
                # the view -- but the guide is support measured (or walked) before: follow it a safe step at a
                # time. The continuation's best-looking cell instead walked 00802/000003 (2026-11-02) round a
                # landing for 30 actions at the foot of the flight its guide climbed.
                self.surface_goal = None
                self.pursuing = True
                return [xyz, tuple(ahead)]
        path = self.terrain.continuation(obs.pose, self.direction, self.source_height,
                                         guide=guide[-1] if guide else None)
        self.surface_goal = path[-1] if path else None
        return path

    def _guide_window(self, guide, start):
        window, arc = [], 0.
        limit = self.policy.settings.visual_multifloor.recovery.guide_m
        for previous, point in zip(guide[start:], guide[start + 1:]):
            length = math.dist(previous, point)
            if length <= 1e-9:
                continue
            arc += length
            if arc > limit + 1e-9 and window:
                break
            window.append(point)
        return window

    def _retreat_route(self, obs):
        xyz = (obs.pose.x, obs.pose.y, obs.pose.z)
        # A failed attempt can revisit the same coordinate many times. Pick
        # the furthest height-matching revisit in the retreat direction, and
        # never jump back to the beginning of that loop on the next action.
        close = [i for i in range(self.retreat_index, len(self.retreat_path))
                 if math.dist(self.retreat_path[i], xyz) <= 0.4]
        if close:
            self.retreat_index = max(close)
        index = self.retreat_index
        if self.visual:
            self.terrain.return_trail = self.retreat_path[index:]
        # Route through current connected depth support, not a chord across a bend.
        for point in self.retreat_path[index + 1:]:
            if math.dist(xyz, point) < (0.2 if self.visual else 0.4):
                continue
            cell = self.terrain.world.world_to_grid(*point[:2])
            if self.terrain.world.in_bounds(*cell):
                path = self.terrain.path(cell)
                if path and (not self.visual or abs(path[-1][2] - point[2]) <= self.params.stable_height_m):
                    return path
            break
        return []

    def diagnostics(self):
        return {"phase": self.phase, "portal_id": self.portal["id"], "source_floor": self.source_floor,
                "direction": self.direction, "source_height_m": self.source_height,
                "source_platform_xyz": self.source_xyz, "retreat_index": self.retreat_index,
                "destination": self.portal.get("destination"), "destination_height_m": self.destination_height_m,
                "best_rise_m": self.best_rise_m, "started_step": self.started_step,
                "arrival_allowed": self.arrival_allowed, "completion_reason": self.completion_reason,
                "retreat_step": self.retreat_step, "failures": self.failures, "heading": self.heading.diagnostics(),
                "pursuing": self.pursuing, "exit_height_m": self.exit_height}
