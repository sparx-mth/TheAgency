"""Shared active/shadow review boundaries and measured local route attribution."""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
from scipy.ndimage import label

from sparx_agency.core.planning.object_search.world_model.sightlines import cone_observed
from .action_budget import ceil
from .floor_priors import AscentPriors, NoPriors
from .records import FloorStatus
from .snapshot import capture, refresh_bids
from .stay_switch_gate import ReviewContext, StaySwitchGate
from .terminal_options import TerminalOptions
from .transition_cost import TransitionCostEstimator


class FloorReviews:
    def __init__(self, owner):
        self.owner, self.policy = owner, owner.policy
        p, self.settings = self.policy, owner.settings
        self.cost = TransitionCostEstimator(p.episode.action_spec, p.warmup_turns, self.settings, p.settings.multifloor)
        self.pricing = TerminalOptions(self.cost)
        self.priors = NoPriors() if self.settings.priors == "none" else AscentPriors(
            p.prior_tables, p.target.category, p.stair_segmenter if self.settings.room_prior else None)
        self.revision = self.portal_revision = 0
        self.gate = None
        self.last_inspection = -100
        self.reset()

    def reset(self):
        self.last_keys, self.last_portals = set(), set()
        self.last_area = self.last_unique = 0.
        self.last_services = False
        self.last_step, self.next_step, self.survey_step = -1, 0, -1
        self.last_windows = {}
        self.last_groups = set()
        self.inspections = 0
        self.survey_answered = self.no_residual_view = False
        self.trigger, self.evaluation, self.decision = None, None, None
        if self.gate:
            self.gate.reset()

    def services(self):
        p = self.policy
        return bool(self.owner.perception.answered and not any(
            p.fallback.service_unavailable(name, self.owner.state.t) for name in ("detector", "segmenter", "frontier_vlm")))

    def target(self):
        p = self.policy
        return p.closing.active or (self.owner.cross_level_cue != self.owner.state.t
                                    and any(p.target.accepts(d.cls) for d in p.perception.detections))

    def observe(self, obs, world):
        owner, p, progress = self.owner, self.policy, self.owner.progress
        state, registry = owner.state, owner.registry
        if self.gate is None:
            self.gate = StaySwitchGate(owner.budget, owner.history, registry, self.cost)
        if self.settings.room_prior:
            self.priors.remember(owner.last_frame, obs.rgb, owner.perception.normalized)
        snap = owner.snapshot = capture(p, obs, world, state.visit_epoch)
        progress.observe(snap, owner.last_frame.detector_answered, p.sight.last_seen)
        if snap.valid:
            progress.retirements(p.frontiers.registry.retirements)
        state.next_node_id = max(state.next_node_id, p.frontiers.registry.next_id)
        state.scores.update(p.frontiers.scores)
        registry.locate(snap, lambda portal: owner.history.permits_new(portal) or owner.history.permits_return(portal),
                        p.building.terrain if owner.active else owner.shadow_terrain)
        portals = registry.on_floor(snap.floor_id)
        progress.floor.portal_ids.update(portal.id for portal in portals)
        self.decision = self.trigger = None
        service = self.services()
        if not service or self.target() or not snap.valid:
            self.gate.reset()
        if not snap.valid:
            self.trigger = "invalid_snapshot"
            return
        if self.target():
            progress.finish_attempt("target")
        elif not service:
            progress.finish_attempt("service_failure")
        self._attribute(obs)
        preview = owner.estimator.estimate(snap, progress)
        available = {portal.id for portal in portals if registry.eligible(portal, obs.step)}
        keys = {b.key for b in snap.bids if b.admissible}
        area = len(progress.floor.ever_inspected) * world.resolution ** 2
        if registry.revision != self.portal_revision:
            self.portal_revision = registry.revision
            self.revision += 1
        if available - self.last_portals:
            self.trigger = "portal_confirmed"
        elif p.frontiers.registry.retirements:
            self.trigger = "retirement"
        elif service and not self.last_services:
            self.trigger = "perception_restored"
        elif keys != self.last_keys:
            self.trigger = "inventory_change"
        elif ({g.group_id for g in preview.opportunities} != self.last_groups
              or sum(g.unique_unknown_m2 for g in preview.opportunities) - self.last_unique >= .50 - 1e-9):
            self.trigger = "opportunity_change"
        elif area - self.last_area >= 1. - 1e-9:
            self.trigger = "area_change"
        elif obs.step >= self.next_step:
            self.trigger = "periodic"
        for portal in portals:
            if portal.id not in available:
                continue
            x, y = world.world_to_grid(*portal.entry[:2])
            q = self.cost.quote(portal, snap.distance_m[y, x], snap.origin_xy, snap.yaw, snap.step, state.T)
            old = self.last_windows.get(portal.id)
            windows = q.t_preferred - obs.step, q.t_latest - obs.step
            if old and any(a > 0 >= b for a, b in zip(old, windows)):
                self.trigger = "departure_window"
            self.last_windows[portal.id] = windows
        self.last_services = service

    def _attribute(self, obs):
        p, owner = self.policy, self.owner
        progress, snap = owner.progress, owner.snapshot
        a = progress.attempt
        if not a:
            return
        route = p.route_memory
        if math.isfinite(route.best_remaining) and route.path:
            progress.route_progress(route.best_remaining)
        retired = {("visual", t.birth.node_id): t.reason for t in p.frontiers.registry.retirements}
        reason = next((retired[key] for key in a.group.member_keys if key in retired), None)
        if progress.stalled_attempt:
            reason = reason or "stall"
        if route.cleared in ("no_progress", "frontier_repeatedly_blocked", "frontier_unreachable", "refused_fallback_step"):
            reason = reason or "blocked"
        if reason:
            estimate = owner.estimator.estimate(snap, progress)
            progress.update_groups(estimate)
            viewed = reason == "reached" or (reason in ("discovered", "sealed")
                                             and math.dist(snap.origin_xy, a.group.anchor_xy) <= 2.)
            progress.finish_attempt(reason, resolution=snap.raw_world.resolution, viewed=viewed)
            self.trigger = "attempt_" + reason

    def adopted(self, obs):
        owner, p = self.owner, self.policy
        if (owner.estimate is None or owner.snapshot is None or owner.snapshot.step != obs.step
                or not owner.snapshot.valid or not self.services() or not p._frontier_route(p.route_memory.kind)):
            return
        route = p.route_memory
        if not route.path or not route.goal:
            return
        key = ("visual", p.frontiers.current)
        if p.frontiers.current is None:
            bid = next((b for b in owner.snapshot.bids if b.admissible and math.dist(b.xy, route.goal) <= 1e-6), None)
            if not bid:
                return
            key = bid.key
        group = next((g for g in owner.estimate.opportunities if key in g.member_keys), None)
        if group:
            distance = route.best_remaining
            if not math.isfinite(distance):
                distance = next(b.d_m for b in owner.snapshot.bids if b.key == key)
            owner.progress.start_attempt(group, distance)

    def _return_value(self, portal, horizon):
        saved = self.owner.history.frozen.get(portal.destination)
        return self.pricing.residual(*saved, portal.path, horizon) if saved else None

    def residual_view(self, obs, world):
        """Find a bounded, reachable camera pose for an unassigned region, without changing sight."""
        snap, floor = self.owner.snapshot, self.owner.progress.floor
        if not snap.valid:
            return None
        assigned = frozenset().union(*(g.known_uninspected for g in floor.groups))
        unseen = floor.mapped - floor.inspected - assigned
        if len(unseen) * world.resolution ** 2 <= self.settings.scheduler.exhaustion_m2:
            return None
        mask = np.zeros(world.grid.shape, bool)
        mask.flat[list(unseen)] = True
        regions, count = label(mask)
        y, x = np.nonzero(mask)
        ids = regions[y, x]
        here = obs.pose.position()[:2]
        candidates = []
        for i in np.argsort(-np.bincount(ids, minlength=count+1)[1:], kind="stable")[:8] + 1:
            group = ids == i
            centre = world.grid_to_world(float(x[group].mean()), float(y[group].mean()))
            nearest = np.argmin(snap.distance_m[y[group], x[group]])
            near = world.grid_to_world(x[group][nearest], y[group][nearest])
            for stand in (here, near):
                cell = world.world_to_grid(*stand)
                d = snap.distance_m[cell[1], cell[0]]
                if not math.isfinite(d) or ceil(d / self.cost.stride) + 3 > self.settings.scheduler.survey_actions:
                    continue
                yaw = math.atan2(centre[1] - stand[1], centre[0] - stand[0])
                seen = cone_observed(world, stand, yaw, math.pi/4, 0., self.settings.estimator.range_m)
                gain = int((seen & mask).sum())
                if gain:
                    candidates.append((-gain, d, stand, yaw))
        return min(candidates)[2:] if candidates else None

    def freeze(self, obs):
        """Retain the latest reachable source residual, never the destination's rolling grid."""
        owner = self.owner
        if owner.snapshot is None or not owner.snapshot.valid or owner.progress is None:
            return owner.snapshot, owner.estimate
        snap = refresh_bids(owner.snapshot, self.policy, obs, self.policy.last_world)
        if owner.approach is not None:
            snap = self._revalidated_order(snap, owner.approach.source)
        return snap, owner.estimator.estimate(snap, owner.progress)

    @staticmethod
    def _revalidated_order(snap, old):
        live = {b.node_id: b.raw_p for b in snap.bids if b.admissible and b.source == "visual"}
        if old.trusted_order and all(live.get(i) is not None for i in old.ordered_ids):
            return replace(snap, ordered_ids=old.ordered_ids, solver_source=old.solver_source,
                           route_source=old.route_source, status=old.status, guarantee=old.guarantee,
                           solver_record=old.solver_record, capped_ids=old.capped_ids)
        return snap

    def evaluate(self, obs, world, trigger, *, unspent=None, recheck=-1):
        owner, p, state = self.owner, self.policy, self.owner.state
        if self.last_step == obs.step:
            return self.decision
        if owner.snapshot is None or owner.snapshot.step != obs.step or owner.budget.remaining() <= 1:
            return None
        if trigger == "committed" and self.trigger is None and recheck < 0:
            return None
        snap = owner.snapshot = refresh_bids(owner.snapshot, p, obs, world)
        if recheck >= 0 and owner.approach is not None:
            # A live order is released at selection. Revalidate the old order for comparison only.
            snap = owner.snapshot = self._revalidated_order(snap, owner.approach.source)
        progress, floor = owner.progress, owner.progress.floor
        service = self.services()
        state.scores.update(p.frontiers.scores)
        first = len(self.priors.events)
        estimate = owner.estimator.estimate(snap, progress, self.priors.room if self.settings.room_prior else None)
        keys = {b.key for b in snap.bids if b.admissible and b.source != "squeeze"}
        area = len(floor.ever_inspected) * world.resolution ** 2
        unique = sum(g.unique_unknown_m2 for g in estimate.opportunities)
        groups_changed = {g.group_id for g in floor.groups} != {g.group_id for g in estimate.opportunities}
        material = area - self.last_area >= 1. - 1e-9 or unique - self.last_unique >= .5 - 1e-9
        if groups_changed or material:
            self.revision += 1
        portals = owner.registry.on_floor(snap.floor_id)
        neighbors = {(q.floor_id, q.direction, q.destination) for q in owner.registry.portals.values()
                     if owner.registry.confirmed(q, obs.step) or q.edge_id is not None}
        factors = {}
        if self.settings.floor_prior:
            factors = {q.id: self.priors.floor(q, owner.history, neighbors) for q in portals
                       if owner.history.permits_new(q)}
        if estimate.new_groups or material:
            self.no_residual_view = False
        evaluation = self.evaluation = self.pricing.evaluate(
            snap, estimate, portals, owner.budget, returning={q.id for q in portals if owner.history.permits_return(q)},
            residual=self._return_value, floor_factor=lambda q: factors.get(q.id, 1.),
            eligible_ids={q.id for q in portals if owner.registry.eligible(q, obs.step)},
            unspent=unspent, omit_unused=self.no_residual_view)
        live = trigger == "committed" and snap.committed_id is not None
        progress_recent = floor.search_actions - progress.last_progress_action <= 10
        stall = (self.trigger == "attempt_stall" or progress.stalled_attempt or estimate.stalled) and not progress_recent
        first_leg = evaluation.legs[0].actions if evaluation.legs else 0
        expiring = any(o.k == 0 and o.feasible and o.t_latest - obs.step <= first_leg for o in evaluation.options)
        useful = live and any(("visual", snap.committed_id) in g.member_keys and g.high_gain > 0
                              for g in estimate.opportunities)
        context = ReviewContext(
            self.trigger or trigger, floor.search_actions, obs.pose.position(), obs.pose.camera_pitch, self.revision,
            owner.motion.reserve(obs), services=service, target=self.target(),
            warmed=p.warmup_actions >= p.warmup_turns, stable=not p.mapping.atlas.in_transition and p.building.storey_confirmed,
            useful_leg=useful, interrupt=expiring or stall, route_progress=progress_recent,
            opening=bool(estimate.new_groups), can_inspect=not live and p.camera_control.inspection is None,
            inspections=self.inspections, last_inspection=self.last_inspection, survey_step=self.survey_step,
            survey_answered=self.survey_answered, no_residual_view=self.no_residual_view, recheck=recheck)
        decision = self.decision = self.gate.review(snap, estimate, evaluation, context)
        owner.estimate = replace(estimate, exhausted=self.gate.exhausted, stay_gain_eq_m2=evaluation.stay)
        progress.update_groups(owner.estimate)
        floor.last_review = decision
        floor.status = FloorStatus.EXHAUSTED if self.gate.exhausted else FloorStatus.ACTIVE
        self.last_keys, self.last_area, self.last_unique = keys, area, unique
        self.last_groups = {g.group_id for g in estimate.opportunities if g.representative[0] != "squeeze"}
        self.last_portals = {q.id for q in portals if owner.registry.eligible(q, obs.step)}
        urgent = estimate.stalled or any(o.t_latest is not None and 0 <= o.t_latest - obs.step <= 20 for o in decision.options)
        cfg = self.settings.scheduler
        self.last_step, self.next_step = obs.step, obs.step + (cfg.urgent_actions if urgent else cfg.review_actions)
        owner.diagnostics.review(snap, owner.estimate, context, evaluation, decision, self.priors.events[first:], self.next_step)
        return decision
