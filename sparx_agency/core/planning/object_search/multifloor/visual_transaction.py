"""One-use flight authorization and physical circuit breaker around StairTraversal."""
from __future__ import annotations

from dataclasses import dataclass
import math

from sparx_agency.core.planning.objnav.errors import ObjNavInternalError
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction
from sparx_agency.core.planning.objnav.types.command import NavigationCommand
from .action_budget import angle
from .records import PortalState, Transition
from .stair_traversal import StairTraversal, source_trace


@dataclass(frozen=True)
class EntryAuthorization:
    floor_id: int
    epoch: int
    portal_id: int
    step: int
    direction: int
    kind: str
    revision: int
    entry: tuple
    guide: tuple


class VisualTransaction:
    """Only the coordinator can issue a token. A measured retreat needs no strategic vote."""
    def __init__(self, coordinator):
        self.owner = coordinator
        self.policy = coordinator.policy
        self.building = self.policy.building
        self.state, self.budget = coordinator.state, coordinator.budget
        self.token = None
        self.records = []
        self.last_block = -1
        self.quote = self.departure = None
        self.refusals = 0

    def reserve(self, obs, yaw=None):
        trace = source_trace(self.building, obs.pose.position())
        return self.budget.retreat_reserve(self._append_step(trace, obs.pose.yaw if yaw is None else yaw))

    def _append_step(self, trace, yaw):
        x, y, z = trace[-1]
        d = self.budget.stride
        return trace + [(x + d * math.cos(yaw), y + d * math.sin(yaw), z)]

    def authorize(self, obs, portal, quote, decision):
        self.token = None
        s, p, b = self.state, self.policy, self.building
        returning = quote.kind == "return"
        history = self.owner.history
        permitted = history.permits_return(portal) if returning else history.permits_new(portal)
        if (not self.owner.active or not b.storey_confirmed or b.transition or p.mapping.atlas.in_transition
                or self.owner.reviews.target() or not self.owner.reviews.services() or s.selected_portal != portal.id
                or s.transaction is not None or not permitted or not portal.entry or s.t != obs.step
                or (decision.action, decision.k, decision.portal_id, decision.floor_id, decision.epoch)
                != ("SWITCH", 0, portal.id, s.active_floor, s.visit_epoch)
                or quote.portal_id != portal.id or quote.direction != portal.direction
                or quote.k or quote.align or quote.validation or quote.approach_actions
                or quote.entry_xy != portal.entry[:2] or not quote.feasible or decision.step > obs.step
                or p.mapping.integrated_step != obs.step or self.owner.snapshot is None or not self.owner.snapshot.valid
                or self.owner.snapshot.map_revision != p.mapping.map_revision
                or math.dist(obs.pose.position()[:2], portal.entry[:2]) > p.converter_params.goal_tolerance_m + 1e-9
                or abs(obs.pose.z - p.mapping.atlas.elevation_m) > b.params.stable_height_m
                or not self.budget.can_start(quote, self.reserve(obs), returning)):
            return None
        guide = self.owner.registry.validate(portal, obs, b.terrain, p.episode.action_spec)
        if not guide:
            return None
        self.token = EntryAuthorization(s.active_floor, s.visit_epoch, portal.id, obs.step, portal.direction,
                                        quote.kind, p.mapping.map_revision, portal.entry, guide)
        self.quote = quote
        return self.token

    def commit(self, obs, token, selected_step):
        s, p, b = self.state, self.policy, self.building
        issued, self.token = self.token, None
        if token is None or issued is not token:
            raise ObjNavInternalError("missing or consumed stair authorization")
        portal = self.owner.registry.portals[token.portal_id]
        if (self.owner.reviews.target() or b.transition or p.mapping.atlas.in_transition or not self.owner.active
                or not self.owner.registry.eligible(portal, obs.step) or s.t != token.step
                or (s.active_floor, s.visit_epoch, s.selected_portal, obs.step, portal.direction,
                    p.mapping.map_revision, portal.entry) != (token.floor_id, token.epoch, token.portal_id,
                    token.step, token.direction, token.revision, token.entry)):
            raise ObjNavInternalError("stale stair authorization")
        self.departure = self.owner.reviews.freeze(obs)
        self.owner.approach = None
        self.owner.release(obs, "stair_commit")
        b.active = dict(self.owner.registry.projection(portal), path=token.guide,
                        avoid_floors=sorted(s.closed - {portal.destination}))
        b.transition = StairTraversal(b, obs, first_floor=False)
        if token.kind == "return":
            s.returns_used += 1
        portal.attempts += 1
        portal.state = PortalState.TRAVERSING
        self._start(obs, token.kind, portal.id, selected_step,
                    self.budget.outbound_limit(self.quote, token.kind == "return"))
        return self.plan(obs)

    def accidental(self, obs):
        s, b = self.state, self.building
        self.token = self.quote = None
        self.owner.release(obs, "unauthorized_departure")
        sign = 1 if obs.pose.z > self.policy.mapping.atlas.elevation_m else -1
        b.active = dict(id=None, direction=sign, path=tuple(b.source_trail), selected_by="accidental")
        b.transition = StairTraversal(b, obs, first_floor=False)
        self._start(obs, "accidental", None, obs.step, 0)
        self._retreat(obs, "unauthorized_departure")
        s.selected_portal = None

    def spawn(self, obs):
        self.quote = self.token = None
        self._start(obs, "spawn", None, obs.step, self.budget.traversal_limit)

    def _start(self, obs, kind, portal_id, selected, limit):
        t, s = self.building.transition, self.state
        self.refusals, self.wrong, self.best_rise, self.new_distance = 0, 0, 0., 0.
        self.visited = set()
        self.retreat_cap = self.budget.retreat_limit
        self.last_position = obs.pose.position()
        s.transaction = Transition(kind, t.source_floor, t.source_height, portal_id, t.direction,
                                   t.portal.get("destination"), selected, obs.step, "TRAVERSE", obs.step,
                                   t.trace, obs.step, outbound_limit=limit, return_reserve=self.budget.retreat_reserve(t.trace))
        self.records.append(s.transaction)
        s.phase = "TRAVERSE"
        if kind != "spawn":
            self.building.events.append(dict(action=obs.step, event="traversal_started", portal_id=portal_id,
                                             direction=t.direction, selected_by=kind, stair_source="observed"))

    def blocked(self, obs):
        if self.last_block != obs.step:
            self.last_block = obs.step
            self.refusals += 1
            self.building.blocked(obs)
            self.policy._blocked += 1

    def _retreat(self, obs, reason):
        t, tx = self.building.transition, self.state.transaction
        if tx.retreat_step is not None:
            return
        t.begin_retreat(obs, reason)
        tx.retreat_step, tx.reason, tx.phase_start = obs.step, reason, obs.step
        self.refusals = 0
        self.retreat_cap = min(self.budget.retreat_limit, self.budget.remaining() - 1)
        if tx.portal_id is not None:
            self.owner.registry.portals[tx.portal_id].state = PortalState.RETREATING

    def _limit(self, obs):
        t, tx = self.building.transition, self.state.transaction
        cfg = self.owner.settings.recovery
        xyz = obs.pose.position()
        moved = math.dist(xyz[:2], self.last_position[:2])
        rise = t.direction * (obs.pose.z - t.source_height)
        if moved > .04:
            self.refusals = 0
            self.wrong = self.wrong + 1 if rise < -cfg.wrong_direction_m else 0
            cell = tuple(round(value / t.terrain.resolution) for value in xyz)
            if cell not in self.visited and t.terrain.measured_endpoint(*t.terrain.start):
                self.visited.add(cell)
                self.new_distance += moved
            self.last_position = xyz
        tx.max_signed_rise = t.best_rise_m
        if rise >= self.best_rise + cfg.progress_rise_m or self.new_distance >= cfg.progress_path_m:
            tx.progress_step = obs.step
            self.best_rise, self.new_distance = max(self.best_rise, rise), 0.
        if tx.retreat_step is not None:
            return None
        if self.wrong >= 2:
            return "wrong_direction"
        if (tx.kind == "new" and any(abs(self.owner.history.floors[i].elevation_m - xyz[2]) <= t.params.floor_match_m
                                    for i in self.state.closed)):
            return "history_closed"
        if t.failures >= min(4, t.params.max_failures) or t.failed_sweeps >= 2:
            return "blocked"
        if obs.step - tx.commit_step >= tx.outbound_limit:
            return "budget"
        if obs.step - min(t.last_progress_step, tx.progress_step) >= cfg.stall_actions:
            return "stall"
        if not self.budget.can_advance(self.budget.retreat_reserve(t.trace)):
            return "retreat_reserve"
        return None

    def halt(self, reason):
        t, tx = self.building.transition, self.state.transaction
        if t is not None:
            t.phase, t.completion_reason = "SAFE_HALT", reason
        if tx is not None:
            tx.phase, tx.reason = "SAFE_HALT", reason
            if tx.portal_id is not None:
                self.owner.registry.portals[tx.portal_id].state = PortalState.SAFE_HALT
        self.state.phase, self.policy._action_owner = "SAFE_HALT", "safety"
        return NavigationCommand.stop_here(dict(kind="SAFE_HALT", reason=reason, target_confirmed=False))

    def plan(self, obs):
        t, tx = self.building.transition, self.state.transaction
        reason = self._limit(obs)
        if reason:
            self._retreat(obs, reason)
        if tx.retreat_step is not None:
            if (obs.step - tx.retreat_step >= self.retreat_cap
                    or self.refusals >= min(t.params.retreat_blocked, self.owner.settings.recovery.retreat_blocked)):
                return self.halt("retreat_exhausted")
        try:
            command = t.plan(obs)
            if tx.retreat_step is None and command.waypoints:
                desired = t.path[-1]
                yaw = math.atan2(desired[1] - obs.pose.y, desired[0] - obs.pose.x)
                if angle(obs.pose.yaw, yaw) <= self.policy.episode.action_spec.turn_angle_rad / 2:
                    reserve = self.budget.retreat_reserve(self._append_step(t.trace, obs.pose.yaw))
                    if not self.budget.can_advance(reserve):
                        self._retreat(obs, "retreat_reserve")
                        command = t.plan(obs)
        except ObjNavInternalError:
            raise
        except (ArithmeticError, RuntimeError, ValueError) as exc:
            self.building.events.append(dict(action=obs.step, event="flight_planning_error", error=type(exc).__name__))
            if tx.retreat_step is not None:
                return self.halt("retreat_planning_error")
            self._retreat(obs, "flight_planning_error")
            return self.plan(obs)
        if command.stop:
            return self.halt(t.completion_reason)
        if t.phase == "RETREAT" and tx.retreat_step is None:
            self._retreat(obs, "blocked")
        phase = "EXIT" if t.phase == "CONFIRM_DESTINATION" and command.waypoints else t.phase
        if phase != tx.phase:
            tx.phase_start = obs.step
        self.state.phase = tx.phase = phase
        tx.retreat_index, tx.exit_height, tx.failures = t.retreat_index, t.exit_height, t.failures
        trace = t.retreat_path[t.retreat_index:] if t.retreat_path is not None else t.trace
        tx.return_reserve = self.budget.retreat_reserve(trace)
        self.policy._action_owner = "retreat" if tx.retreat_step is not None else "flight"
        return command

    def filter_action(self, obs, action):
        if action != DiscreteAction.MOVE_FORWARD:
            return action
        t = self.building.transition
        if t is None or not t.path:
            return DiscreteAction.TURN_LEFT
        step = self.budget.stride
        if t.retreat_path is None:
            reserve = self.budget.retreat_reserve(self._append_step(t.trace, obs.pose.yaw))
            if not self.budget.can_advance(reserve):
                return DiscreteAction.TURN_LEFT
        else:
            x, y = obs.pose.x + step * math.cos(obs.pose.yaw), obs.pose.y + step * math.sin(obs.pose.yaw)
            if not any(math.dist(point[:2], (x, y)) <= step for point in t.retreat_path[t.retreat_index:]):
                return DiscreteAction.TURN_LEFT
        return self.building.filter_action(obs, action)

    def settle(self, obs):
        """Called only after the one frozen-map update corroborates a translated, clear exit."""
        b, tx, s = self.building, self.state.transaction, self.state
        atlas, t = self.policy.mapping.atlas, b.transition
        if atlas.in_transition:
            raise ObjNavInternalError("attempted handoff before atlas settlement")
        retreat = t.retreat_path is not None
        expected = "source_platform_returned" if retreat else "destination_platform_confirmed"
        dest = atlas.active_id
        if (not t.arrival_allowed or atlas.completion_reason != expected or (dest == tx.source_id) != retreat
                or (not retreat and tx.expected_id is not None and dest != tx.expected_id)):
            return self.halt("unexpected_settlement")
        tx.settled_step, tx.phase, tx.failures = obs.step, "HANDOFF", t.failures
        tx.exit_height, tx.max_signed_rise = t.exit_height, t.best_rise_m
        if retreat:
            if tx.portal_id is not None:
                self.owner.registry.defer(self.owner.registry.portals[tx.portal_id], obs.step,
                                          tx.reason or "blocked", physical=True)
            if tx.kind == "spawn":
                b._departure_ended = obs.step
            b.events.append(dict(action=obs.step, event="source_verified", portal_id=tx.portal_id, reason=tx.reason))
        else:
            tx.destination_id, tx.reason = dest, "exit_verified"
            edge = atlas.connections[atlas.last_connection]
            if tx.kind == "spawn":
                self.owner.history.bind(dest, atlas.elevation_m, obs.step + 1)
            else:
                self.owner.history.arrive(tx, edge, atlas.elevation_m, obs.step + 1, *self.departure)
                portal = self.owner.registry.portals[tx.portal_id]
                self.owner.registry.complete(portal, edge, obs.step, tx.phase_counts.get("TRAVERSE", 0))
            b.floor_id, b.entered_step, b.arrived_step = dest, obs.step, obs.step
            b.arrived_by, b.storey_confirmed = tx.portal_id, True
            b.events.append(dict(action=obs.step, event="floor_arrival", source=tx.source_id, destination=dest,
                                 direction=tx.direction, reason=t.completion_reason, portal_id=tx.portal_id))
            b.completed.append(dict(t.diagnostics(), destination=dest, action=obs.step))
        b.transition = b.active = b._retreat = None
        b.source_trail = []
        s.transaction = s.selected_portal = None
        return self.owner.handoff(obs, tx, retreat)
