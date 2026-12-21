"""Reversible floor-side motion: inspect or approach a stand, never drive a virtual leaf."""
from __future__ import annotations

from dataclasses import asdict, replace
import math

from sparx_agency.core.planning.objnav.types.command import NavigationCommand
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction
from sparx_agency.core.planning.planners.common.grid_geometry_2d import line_of_sight_clear
from .action_budget import angle, ceil
from .records import PortalState


class PortalApproach:
    def __init__(self, owner, obs, decision):
        self.owner, self.policy = owner, owner.policy
        self.portal = owner.registry.portals[decision.portal_id]
        self.decision, self.epoch, self.started = decision, decision.epoch, obs.step
        self.inspecting = decision.action == "INSPECT"
        self.settings, self.spec = owner.settings, self.policy.episode.action_spec
        self.cfg = self.settings.inspection
        self.quote = next((q for q in decision.options if q.portal_id == self.portal.id and q.k == 0), None)
        self.source = owner.snapshot
        self.estimate = owner.estimate
        self.stand = self.portal.inspection_xy if self.inspecting else self.portal.entry[:2]
        self.failures = self.blocks = self.spent = self.scanned = self.yaw_index = 0
        self.best, self.progress = math.inf, 0
        self.aim = self.result = None
        self.looked_up = self.footing = False
        self.finished = False
        self.limit = 60 if self.inspecting else min(self.settings.cost.approach_limit,
                                                    self.quote.approach_actions + self.settings.cost.approach_slack)
        self.scan_limit = self.cfg.scan_actions if self.inspecting else self.quote.align + self.quote.validation + 3
        self.portal.state = PortalState.INSPECTING if self.inspecting else PortalState.SELECTED
        self.portal.selected_by = decision.reasons[0]
        self.event = dict(portal_id=self.portal.id, epoch=self.epoch, source=decision.floor_id,
                          direction=self.portal.direction, selected_step=obs.step, kind=decision.action,
                          stand=self.stand, status="selected", actions=0, validation_actions=0,
                          quote=asdict(self.quote) if self.quote else None)
        owner.approaches.append(self.event)
        if self.inspecting:
            owner.reviews.inspections += 1
            owner.reviews.last_inspection = obs.step
            self.portal.inspections += 1

    def charge(self, action):
        if self.aim is None:
            self.spent += 1
        else:
            self.scanned += 1
            if action in (DiscreteAction.TURN_LEFT, DiscreteAction.TURN_RIGHT):
                self.event["align"] = self.event.get("align", 0) + 1
        self.event.update(actions=self.spent, validation_actions=self.scanned)

    def finish(self, obs, reason, *, defer=False):
        p, owner, portal = self.policy, self.owner, self.portal
        self.finished = True
        self.event.update(status=reason, end_step=obs.step)
        owner.state.selected_portal = owner.motion.token = owner.state.pending_vote = None
        if defer:
            owner.registry.defer(portal, obs.step, reason)
        elif portal.state != PortalState.REJECTED:
            portal.state = PortalState.CONFIRMED if owner.registry.confirmed(portal, obs.step) else PortalState.HYPOTHESIS
        p.camera_control.portal_pitch_deg = None
        p.route_memory.clear("portal_" + reason)
        p.kinematic.invalidate("portal_" + reason)
        p._route = p._goal = None
        owner.reviews.next_step = obs.step + 1
        owner.state.phase, p._action_owner = "SEARCH", "search"
        owner.approach = None

    def _cancel(self, obs, reason, *, defer=True):
        self.finish(obs, reason, defer=defer)
        if self.scanned >= self.scan_limit:
            self.owner.dispatched_step = obs.step
            return self.policy._decision_with_fallback(obs, self.policy.last_world, False)
        self.policy._action_owner = "inspection" if self.inspecting else "approach"
        return NavigationCommand.hold(info=dict(kind="portal_cancelled", reason=reason))

    def _look(self, yaw, pitch):
        self.policy.camera_control.portal_pitch_deg = pitch
        self.policy._action_owner = "inspection" if self.inspecting else "validation"
        self.owner.state.phase = "INSPECT" if self.inspecting else "VALIDATE_ENTRY"
        return NavigationCommand.hold(final_yaw=yaw, info=dict(kind=self.owner.state.phase, portal=self.portal.id))

    def _quote(self, obs, distance, *, at_entry=False, proof=False, exact=0):
        owner, p = self.owner, self.portal
        cost = owner.reviews.cost
        turns = None
        validation = None
        if at_entry:
            turns = 0 if angle(obs.pose.yaw, self.aim) <= cost.turn / 2 + 1e-9 else ceil(angle(obs.pose.yaw, self.aim) / cost.turn)
            validation = 0 if proof else max(1, cost.components(p)[1] - self.scanned)
        back = self.quote.kind == "return"
        entry = owner.snapshot.guarded_world.world_to_grid(*self.stand)
        q = cost.quote(p, distance, obs.pose.position()[:2], obs.pose.yaw, obs.step, owner.state.T,
                       entry_cell=entry, align=turns, validation=validation, exact_actions=exact,
                       minimum=self.settings.scheduler.return_search if back else None)
        if not owner.budget.can_start(q, owner.motion.reserve(obs, p.axis_yaw), back):
            return None
        return replace(self.quote, **asdict(q))

    def _admitted(self, obs, world, quote):
        """A new opening can revoke a departure. Never switch to a different flight mid-route."""
        owner = self.owner
        snap = owner.snapshot
        if not quote or not owner.registry.eligible(self.portal, obs.step):
            return False
        if owner.reviews.last_step == obs.step:
            return True
        if owner.reviews.trigger is None:
            return True
        estimate = owner.estimator.estimate(snap, owner.progress)
        significant = {g.group_id for g in estimate.opportunities if g.group_id in estimate.new_groups
                       and g.unique_unknown_m2 >= 1. - 1e-9}
        protected = owner.reviews.gate._protected(snap, estimate, owner.reviews.evaluation)
        if not significant and not protected:
            return True
        choice = owner.reviews.evaluate(obs, world, "recheck", recheck=self.portal.id,
                                         unspent={self.portal.id: dict(align=quote.align, validation=quote.validation,
                                                                       exact_actions=quote.approach_actions)})
        return choice is not None and choice.action == "SWITCH" and choice.portal_id == self.portal.id

    def plan(self, obs, world):
        p, owner, portal = self.policy, self.owner, self.portal
        snap, s = owner.snapshot, owner.state
        if owner.reviews.target():
            return self._cancel(obs, "local_target", defer=False)
        allowed = owner.history.permits_new(portal) or owner.history.permits_return(portal)
        if (not allowed or self.epoch != s.visit_epoch or not snap.valid or portal.floor_id != s.active_floor
                or not owner.reviews.services() or obs.step < portal.cooldown_until and portal.state != PortalState.REJECTED):
            return self._cancel(obs, "entry_lost")
        if self.blocks >= min(3, p.settings.multifloor.approach_failures):
            return self._cancel(obs, "blocked")
        if not self.inspecting:
            if (not portal.entry or not owner.registry.eligible(portal, obs.step)
                    or math.dist(portal.entry[:2], self.stand) > self.cfg.entry_radius_m):
                return self._cancel(obs, "entry_lost")
            self.stand = portal.entry[:2]
        cell = world.world_to_grid(*self.stand)
        if not world.in_bounds(*cell) or not world.is_free(*cell) or not p.floor_guard.goal_allowed(
                obs, world, self.stand, "portal"):
            return self._cancel(obs, "entry_lost")
        d = float(snap.distance_m[cell[1], cell[0]])
        if not math.isfinite(d) or not math.isfinite(snap.cost[cell[1], cell[0]]):
            return self._cancel(obs, "entry_lost")
        xy = (obs.pose.x, obs.pose.y)
        arrived = (math.dist(xy, self.stand) <= p.converter_params.goal_tolerance_m + 1e-9
                   and line_of_sight_clear(world.grid != world.values.free, *world.world_to_grid(*xy), *cell))
        if not arrived:
            if self.aim is not None or self.spent >= self.limit:
                return self._cancel(obs, "entry_lost")
            if d <= self.best - .10 + 1e-9:
                self.best, self.progress = d, self.spent
            if self.spent - self.progress >= 12:
                return self._cancel(obs, "stall")
            kind = ("inspection/" if self.inspecting else "portal/") + str(portal.id)
            command = p._navigate(obs, world, self.stand, kind, retire=False, exact_goal=True)
            if command is None:
                self.failures += 1
                if self.failures >= min(3, p.settings.multifloor.approach_failures):
                    return self._cancel(obs, "blocked")
            else:
                self.failures = 0
            exact = len(command.actions) if command is not None else 0
            if self.inspecting:
                walk = max(exact, owner.reviews.cost.travel(d, xy, self.stand, obs.pose.yaw)[0])
                if (not owner.reviews.gate.exhausted and walk > self.cfg.detour_actions
                        or not self._inspection_budget(obs, walk)):
                    return self._cancel(obs, "budget")
            else:
                quote = self._quote(obs, d, exact=exact)
                if not self._admitted(obs, world, quote):
                    return self._cancel(obs, "local_opportunity" if quote else "budget", defer=False)
                portal.state = PortalState.APPROACHING
            s.phase = "INSPECT" if self.inspecting else "APPROACH_STAIRS"
            p._action_owner = "inspection" if self.inspecting else "approach"
            p.camera_control.portal_pitch_deg = 0.
            return command or NavigationCommand.hold(info=dict(kind="portal_route_retry"))
        if self.aim is None:
            self.aim = (math.atan2(portal.centroid_xy[1] - xy[1], portal.centroid_xy[0] - xy[0])
                        if self.inspecting else portal.axis_yaw)
            p.route_memory.clear("at_stair_stand")
            p._route = p._goal = None
        if self.inspecting:
            if not self._inspection_budget(obs, 0):
                return self._cancel(obs, "budget")
        else:
            portal.state = PortalState.VALIDATING
            self.aim = portal.axis_yaw
            quote = self._quote(obs, 0., at_entry=True)
            if not self._admitted(obs, world, quote):
                return self._cancel(obs, "local_opportunity" if quote else "budget", defer=False)
        return self._scan(obs)

    def _inspection_budget(self, obs, walk):
        p, cost = self.portal, self.owner.reviews.cost
        stand = replace(p, entry=p.entry or (*self.stand, p.anchor_z))
        quote = cost.quote(stand, math.dist(self.stand, stand.entry[:2]), self.stand,
                           obs.pose.yaw, obs.step, self.owner.state.T)
        return (quote.feasible and self.owner.budget.available >= walk + max(0, self.scan_limit - self.scanned)
                + quote.upper_actions + self.settings.scheduler.min_search)

    def _scan(self, obs):
        owner, portal = self.owner, self.portal
        cfg, pose = self.cfg, obs.pose
        turn, tilt = self.spec.turn_angle_rad, self.spec.tilt_angle_rad
        remaining = self.scan_limit - self.scanned
        restore = ceil(abs(pose.camera_pitch) / tilt)
        aligned = angle(pose.yaw, self.aim) <= turn / 2 + 1e-9
        if self.inspecting and aligned:
            if owner.registry.eligible(portal, obs.step):
                self.result = "inspected"
            elif owner.registry.clear_view(portal, obs, owner.perception.points, owner.perception.answered,
                                           portal.last_geometry_step == obs.step or any(
                                               c["direction"] == portal.direction for c in self.policy.building.terrain.candidates)):
                self.result = "rejected"
                owner.perception.suppressed[portal.floor_id, portal.direction].update(portal.support_cells)
        if not self.inspecting and aligned and (portal.direction > 0 or pose.camera_pitch > 0):
            quote = self._quote(obs, 0., at_entry=True, proof=True)
            if quote:
                token = owner.motion.authorize(obs, portal, quote, self.decision)
                if token:
                    self.event.update(status="committed", end_step=obs.step, unspent=asdict(quote))
                    self.policy.camera_control.portal_pitch_deg = None
                    return owner.motion.commit(obs, token, self.started)
        if remaining <= restore or self.result:
            if restore and remaining > 0:
                return self._look(None, 0.)
            return self._cancel(obs, self.result or "missing_evidence", defer=self.result != "inspected")
        if self.yaw_index == 0 and not aligned:
            return self._look(self.aim, math.degrees(pose.camera_pitch))
        if portal.direction < 0:
            desired = 30. if pose.camera_pitch < tilt - 1e-9 else 60.
            if portal.last_geometry_step == obs.step and pose.camera_pitch >= tilt - 1e-9:
                desired = math.degrees(pose.camera_pitch)
        else:
            if (not self.looked_up and owner.perception.upper_pixels > cfg.upper_pixels
                    and math.dist(pose.position()[:2], portal.centroid_xy) <= cfg.near_m and remaining >= 3):
                self.looked_up = True
                return self._look(self.aim, -30.)
            if pose.camera_pitch < -1e-9:
                return self._look(self.aim, 0.)
            if not self.footing and self.yaw_index >= 4:
                self.footing, self.yaw_index = True, 0
            desired = 30. if self.footing else 0.
        if abs(math.radians(desired) - pose.camera_pitch) > 1e-6:
            if remaining <= ceil(abs(math.radians(desired)) / tilt):
                self.result = "missing_evidence"
                return self._look(None, 0.)
            return self._look(self.aim, desired)
        offsets = (0, 1, -1, 0)
        while self.yaw_index < len(offsets):
            target = self.aim + offsets[self.yaw_index] * turn
            if angle(pose.yaw, target) > turn / 2 + 1e-9:
                return self._look(target, desired)
            self.yaw_index += 1
        if portal.direction > 0 and not self.footing and remaining >= 2:
            self.footing, self.yaw_index = True, 0
            return self._look(self.aim, 30.)
        self.result = "missing_evidence"
        if restore:
            return self._look(None, 0.)
        return self._cancel(obs, self.result)
