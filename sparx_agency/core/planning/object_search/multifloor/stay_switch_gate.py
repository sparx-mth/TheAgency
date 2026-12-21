"""Vetoes, irreversible-choice margin and evidence-separated votes for one review boundary."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

from .portal_registry import independent
from .records import GateDecision, PortalState, Vote


def clip(x):
    return min(1., max(0., x))


def margin(estimate, search_actions, horizon):
    low, high = estimate.size_interval
    uncertainty = clip((high - low) / max(1., high))
    diversity = (clip(estimate.effective_count / 4) + estimate.angular_entropy + clip(estimate.spread_m / 6)) / 3.
    pressure = clip((200 - horizon) / 140.)
    productivity = (clip(estimate.Y20 / max(.02, estimate.Y60))
                    if estimate.Y20 is not None and estimate.Y60 is not None else 1.)
    coverage = estimate.inspected_m2 / high if high else 0.
    return (5 + 3 * uncertainty + 2 * diversity + 3 * (1 - coverage) + 2 * productivity
            + 2 * (1 - clip(search_actions / 200)) - 2 * pressure)


def advantage(option, penalty):
    return option.eta * option.gain_destination - (option.gain_stay - option.gain_prefix) - penalty


def winner(options, *, exhaustion=False):
    def value(o):
        return o.eta / (1 + o.upper_actions) if exhaustion else o.delta
    valid = [o for o in options if o.feasible and value(o) is not None and value(o) > 1e-9]
    if not valid:
        return None
    peak = max(map(value, valid))
    tied = [o for o in valid if peak - value(o) <= 1e-9]
    longest = max(o.k for o in tied)
    eta = max(o.eta for o in tied if o.k == longest)
    return min((o for o in tied if o.k == longest and eta - o.eta <= 1e-9),
               key=lambda o: (o.upper_actions, o.portal_id))


@dataclass(frozen=True)
class ReviewContext:
    trigger: str
    search_actions: int
    pose_xyz: tuple
    pitch: float
    revision: int
    reserve: int
    services: bool = True
    target: bool = False
    warmed: bool = True
    stable: bool = True
    useful_leg: bool = False
    interrupt: bool = False
    route_progress: bool = False
    opening: bool = False
    can_inspect: bool = True
    inspections: int = 0
    last_inspection: int = -100
    survey_step: int = -1
    survey_answered: bool = False
    no_residual_view: bool = False
    recheck: int = -1


class StaySwitchGate:
    def __init__(self, budget, history, registry, cost):
        self.budget, self.state = budget, budget.state
        self.history, self.registry, self.cost = history, registry, cost
        self.settings, self.cfg = budget.settings, budget.settings.scheduler
        self.reset()

    def reset(self):
        self.first_empty = self.last = None
        self.survey_due = self.exhausted = False
        self.state.pending_vote = None

    def _protected(self, snap, estimate, evaluation):
        if self.settings.strategy == "geometric":
            return set()
        groups = {k: g for g in estimate.opportunities for k in g.member_keys}
        protected = set()
        for bid in snap.bids:
            g = groups.get(bid.key)
            if (not bid.admissible or bid.d_m is None or not g or g.failures >= 2
                    or (bid.raw_p or 0.) < self.cfg.protected_fraction or bid.q < self.cfg.protected_quality_fraction
                    or g.unique_m2 < self.cfg.protected_area_m2):
                continue
            travel, _ = self.cost.travel(bid.d_m, snap.origin_xy, bid.xy, snap.yaw)
            if travel + self.cost.cfg.look_actions <= self.budget.available:
                protected.add(g.group_id)
        return protected

    def _exhaustion(self, snap, estimate, evaluation, ctx, protected, unsafe):
        self.survey_due = False
        self.exhausted = False
        useful = any(g.reachable and (g.high_gain >= self.settings.estimator.new_area_m2
                     or (not g.attempts and g.unique_m2 >= self.settings.estimator.new_area_m2))
                     for g in estimate.opportunities)
        checked = (self.first_empty is not None and self.first_empty < ctx.survey_step <= snap.step
                   and ctx.survey_answered)
        actionable = sum(g.high_gain for g in estimate.opportunities)
        if checked and not ctx.no_residual_view:
            actionable += evaluation.unused_gain
        if (unsafe or ctx.route_progress or ctx.opening or ctx.useful_leg or useful or protected
                or snap.solver_source == "fallback" or snap.route_source == "fallback"
                or actionable > self.cfg.exhaustion_m2 + 1e-9):
            self.first_empty = None
            return
        if self.first_empty is None:
            self.first_empty = snap.step
        self.survey_due = not checked
        self.exhausted = checked and snap.step - self.first_empty >= self.cfg.vote_min_actions

    def _inspection(self, snap, estimate, ctx, portals):
        cfg = self.settings.inspection
        if (not ctx.can_inspect or ctx.useful_leg or ctx.inspections >= cfg.per_visit
                or snap.step - ctx.last_inspection < cfg.cooldown_actions or ctx.recheck >= 0):
            return None
        candidates = []
        for p in portals:
            if (not self.history.permits_new(p) and not self.history.permits_return(p)
                    or self.registry.eligible(p, snap.step) or p.inspection_xy is None
                    or p.inspections >= cfg.per_portal or p.failures >= self.settings.recovery.failed_flights
                    or p.state in (PortalState.COMPLETED, PortalState.REJECTED, PortalState.SAFE_HALT)
                    or snap.step < p.cooldown_until):
                continue
            x, y = snap.guarded_world.world_to_grid(*p.inspection_xy)
            d = float(snap.distance_m[y, x])
            if not math.isfinite(d):
                continue
            approach, yaw = self.cost.travel(d, snap.origin_xy, p.inspection_xy, snap.yaw)
            if approach > cfg.detour_actions and not self.exhausted:
                continue
            stand = replace(p, entry=p.entry or (*p.inspection_xy, p.anchor_z))
            distance = 0.
            if p.entry:
                from .terminal_options import DEPOT, Metric, PricingError
                try:
                    origin = replace(snap, origin_xy=p.inspection_xy, depot_cell=(x, y))
                    key = ("portal", p.id)
                    distance = Metric(origin, {key: p.entry[:2]}).distance(DEPOT, key)
                except PricingError:
                    continue
            q = self.cost.quote(stand, distance, p.inspection_xy, yaw, snap.step, self.state.T)
            if (not q.feasible or self.budget.available < approach + cfg.scan_actions + q.upper_actions
                    + self.cfg.min_search):
                continue
            near = math.dist(snap.origin_xy, p.centroid_xy) <= cfg.near_m
            if not near and (ctx.opening or not (estimate.stalled or self.exhausted or snap.step >= q.t_preferred - 20)):
                continue
            candidates.append((not near, -p.independent_hits, approach, p.id))
        return min(candidates)[-1] if candidates else None

    def _vote(self, best, snap, ctx):
        s, cfg = self.state, self.cfg
        v = s.pending_vote
        if (v is None or (v.floor_id, v.epoch, v.portal_id, v.entry_cell)
                != (snap.floor_id, snap.epoch, best.portal_id, best.entry_cell)
                or snap.step > v.expires_step or ctx.opening):
            s.pending_vote = Vote(snap.step, snap.floor_id, snap.epoch, best.portal_id, ctx.revision, ctx.pose_xyz,
                                  snap.yaw, ctx.pitch, best.entry_cell, snap.step + cfg.vote_max_actions)
            return 1
        changed = (ctx.revision != v.evidence_revision or ctx.survey_step > v.step
                   or independent((v.pose_xyz, v.yaw, v.pitch), (ctx.pose_xyz, snap.yaw, ctx.pitch),
                                  self.settings.inspection))
        return 2 if changed and snap.step - v.step >= cfg.vote_min_actions else 1

    def review(self, snap, estimate, evaluation, ctx):
        s, cfg, strategy = self.state, self.cfg, self.settings.strategy
        if self.last and self.last.step == snap.step:
            return self.last
        portals = self.registry.on_floor(snap.floor_id)
        by_id = {p.id: p for p in portals}
        common = []
        if not ctx.stable or (s.active_floor, s.visit_epoch) != (snap.floor_id, snap.epoch) or s.transaction:
            common.append("unconfirmed")
        if not snap.valid or not estimate.valid or not evaluation.valid or snap.step != s.t:
            common.append("invalid_snapshot")
        if ctx.target:
            common.append("local_target")
        if not ctx.services:
            common.append("service_backoff")
        if not ctx.warmed:
            common.append("warmup")
        if self.budget.remaining() <= 1:
            common.append("budget")
        protected = self._protected(snap, estimate, evaluation)
        self._exhaustion(snap, estimate, evaluation, ctx, protected, common)
        trigger = self.exhausted or (strategy == "fixed200" and ctx.search_actions >= 200)
        hard_cap = s.returns_used or s.confirmed_count >= self.settings.max_floors or s.new_switches >= self.settings.max_new_switches
        entered = {}
        for i, leg in enumerate(evaluation.legs[:len(snap.ordered_ids)], 1):
            entered.setdefault(leg.group_id, i)
        protect_until = max((entered.get(g, len(snap.ordered_ids) + 1) for g in protected), default=0)
        priced = []
        for o in evaluation.options:
            p = by_id[o.portal_id]
            reasons = list(common)
            back = o.kind == "return"
            if hard_cap and not back:
                reasons.append("floor_cap")
            if not (self.history.permits_return(p) if back else self.history.permits_new(p)):
                reasons.append("history_closed")
            if not o.feasible or o.veto:
                reasons.append(o.veto or "no_usable_entry")
            if not self.registry.eligible(p, snap.step):
                reasons.append("low_reliability" if self.registry.confirmed(p, snap.step) else "missing_evidence")
            if o.feasible and not self.budget.can_start(o, ctx.reserve, back):
                reasons.append("retreat_reserve")
            minimum = cfg.return_search if back else cfg.min_search
            if o.H is not None and o.H < minimum:
                reasons.append("budget")
            if ctx.search_actions < cfg.min_dwell:
                reasons.append("min_dwell")
            if o.k < protect_until or (ctx.useful_leg and not ctx.interrupt and not o.k):
                reasons.append("local_opportunity")
            if o.k and (strategy != "terminal" or trigger or back):
                reasons.append("prefix_not_applicable")
            if back:
                if not self.exhausted or ctx.search_actions < 60 or o.gain_destination is None:
                    reasons.append("history_closed")
            elif not trigger:
                if strategy in ("fixed200", "exhaustion"):
                    reasons.append("strategy_wait")
                if ctx.search_actions < cfg.speculative_dwell:
                    reasons.append("min_dwell")
                if (estimate.sample_count < 2 or o.gain_destination is None or estimate.coverage is None
                        or not snap.trusted_order and (snap.bids or snap.committed_id is not None)):
                    reasons.append("missing_evidence")
            if reasons:
                priced.append(replace(o, feasible=False, veto=reasons[0], vetoes=tuple(dict.fromkeys(reasons))))
            elif trigger and not back:
                priced.append(o)
            else:
                penalty = margin(estimate, ctx.search_actions, o.H)
                priced.append(replace(o, margin=penalty, pressure=clip((200 - o.H) / 140.),
                                      delta=advantage(o, penalty)))
        best = winner([o for o in priced if o.kind == "new"], exhaustion=trigger)
        if best is None and self.exhausted:
            best = winner([o for o in priced if o.kind == "return"])
        action, selected, k, votes = "STAY", None, None, 0
        can_reopen = (not hard_cap or (self.settings.allow_return and not s.returns_used))
        hard = not can_reopen or (priced and all(o.veto in ("budget", "floor_cap", "history_closed") for o in priced))
        disposition = "FINISH_CURRENT_FLOOR" if hard else "STAY_AND_REEVALUATE"
        if not best or best.k:
            s.pending_vote = None
        if best:
            selected, k = best.portal_id, best.k
            if k:
                reasons = ["prefix_first"]
            elif trigger and best.kind == "new":
                action = "SWITCH"
                reasons = ["exhausted_switch" if self.exhausted else "fixed200"]
                s.pending_vote = None
            else:
                votes = 2 if ctx.recheck == best.portal_id else self._vote(best, snap, ctx)
                if votes == 2:
                    action = "SWITCH"
                reasons = [("authorized_return" if best.kind == "return" else "positive_switch")
                           if votes == 2 else "vote_pending"]
        else:
            if (not common and not protected and can_reopen and not ctx.useful_leg and snap.valid
                    and not (evaluation.legs and evaluation.legs[0].gain >= self.settings.estimator.new_area_m2)):
                selected = self._inspection(snap, estimate, ctx, portals)
            if selected is not None:
                action, reasons = "INSPECT", ["inspect"]
            else:
                reasons = common or (["no_portal"] if not portals else
                                     ["no_advantage"] if any(o.feasible for o in priced) else
                                     [r for o in priced for r in o.vetoes] or ["no_usable_entry"])
        vote = s.pending_vote
        self.last = GateDecision(snap.step, snap.floor_id, snap.epoch, ctx.trigger, action, disposition, selected,
                                 k, snap.ordered_ids, tuple(priced), tuple(dict.fromkeys(reasons)),
                                 best.delta if best else None, ctx.revision, vote.step if vote else None, votes,
                                 vote.expires_step if vote else None)
        if action == "SWITCH":
            s.pending_vote = None
        s.last_decision_step = snap.step
        return self.last
