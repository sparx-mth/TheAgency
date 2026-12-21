"""JSON-safe review evidence. Never copy rasters, model objects or images to an episode log."""
from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
import math
from collections import Counter

import numpy as np

from .settings import VERSION

MASKS = frozenset(("unknown", "known_uninspected", "birth_faces", "member_indices", "component_cells",
                   "support_cells", "measured_cells"))


def scalar(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.generic):
        return scalar(value.item())
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if is_dataclass(value):
        return {f.name: scalar(getattr(value, f.name)) for f in fields(value) if f.name not in MASKS}
    if isinstance(value, dict):
        return {str(k): scalar(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scalar(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return scalar(sorted(value))
    raise TypeError("not scalar visual evidence: %s" % type(value).__name__)


class MultiFloorDiagnostics:
    def __init__(self, coordinator):
        self.owner = coordinator
        self.reviews = []
        self.last = {}
        self.events, self.evidence = [], []
        self._portal_states, self._seen, self._times = {}, {}, {}
        self.errors = Counter()

    def begin(self, obs):
        owner = self.owner
        self.before = owner.state.phase
        self.portal = owner.state.selected_portal
        self._times = {name: len(values) for name, values in owner.policy.telemetry.latencies.items()}
        if owner.perception:
            self._times.update({name: len(values) for name, values in owner.perception.latencies.items()})
        owner.proposed = None

    def _portals(self, step):
        if not self.owner.registry:
            return
        for p in self.owner.registry.portals.values():
            if p.state == self._portal_states.get(p.id):
                continue
            self._portal_states[p.id] = p.state
            row = dict(step=step, event="portal_state", portal_id=p.id, state=p.state, floor_id=p.floor_id,
                       direction=p.direction, entry=p.entry, reliability=p.reliability, risers=p.risers,
                       rise_m=p.rise_m, reason=p.reason, edge_id=p.edge_id, failures=p.failures,
                       blacklisted=p.failures >= self.owner.settings.recovery.failed_flights)
            self.events.append(scalar(row))
            if p.id not in self._seen and p.independent_hits >= 2 and p.last_geometry_step >= 0 and p.entry:
                self._seen[p.id] = scalar(row)

    def emitted(self, obs, action):
        owner, step = self.owner, obs.step
        p, state, sense = owner.policy, owner.state, owner.perception
        frame = owner.last_frame
        self._portals(step)
        services = {"status": "final_stop"}
        times = dict(p.telemetry.latencies)
        if sense is not None and sense.step == step:
            services = dict(sense.status, red_pixels=sense.red_count, upper_pixels=sense.upper_pixels,
                            measured_pixels=int(sense.measured.sum()), seed_pixels=int(sense.seed.sum()),
                            boxes=sense.boxes, receipt=getattr(sense.rednet, "last_receipt", None),
                            backoffs=dict(sense.until))
            times.update(sense.latencies)
            components = [dict(scalar(e), cells=len(e.component_cells), measured_cells=len(e.measured_cells))
                          for e in sense.evidence]
            services["components"] = components
            if components or sense.boxes or not sense.answered:
                self.evidence.append(scalar(dict(services, step=step, floor_id=frame.floor_id, epoch=frame.epoch)))
        elapsed = {name: sum(values[self._times.get(name, 0):]) for name, values in times.items()
                   if len(values) > self._times.get(name, 0)}
        floor = owner.progress.floor if owner.progress else None
        tx = state.transaction
        if floor and frame.eligible and p.closing.track is not None and floor.first_target_step is None:
            floor.first_target_step = step
        if floor and state.owner == "handoff":
            floor.orientation_actions += 1
        if owner.reviews.decision and owner.reviews.decision.step == step:
            self.reviews[-1]["emitted_owner"] = state.owner
            self.reviews[-1]["executed_head"] = p.frontiers.current
        phase = state.phase
        if owner.stop_reason == "target_stop":
            phase = "TARGET_STOP"
        proposed = owner.proposed if owner.proposed is not None else action
        remaining = state.T - step
        decision = self.reviews[-1] if self.reviews and self.reviews[-1]["step"] == step else None
        self.last = scalar(dict(
            schema=VERSION, shadow=not owner.active, step=step, frame=frame, floor_id=state.active_floor,
            epoch=state.visit_epoch, plane_m=p.mapping.atlas.elevation_m if p.mapping.atlas.floors else None,
            height_m=obs.pose.z, pitch=obs.pose.camera_pitch, owner=state.owner, phase_before=self.before,
            phase_after=phase, portal_id=state.selected_portal if state.selected_portal is not None else self.portal,
            proposed=proposed.name, emitted=action.name, veto=proposed != action, map_revision=p.mapping.map_revision,
            inventory_step=p.frontiers.inventory_step, inventory_floor=p.frontiers.inventory_floor,
            inventory_shape=p.frontiers.inventory_shape, R=remaining,
            B=max(0, remaining - owner.settings.cost.closing_actions - 1), Q=tx.return_reserve if tx else None,
            search_actions=floor.search_actions if floor else 0, local_actions=floor.local_actions if floor else 0,
            episode_actions=owner.budget.total, newly_inspected_m2=owner.progress.gain if floor and frame.eligible else None,
            services=services, stage_ms=elapsed, review=decision, stop_reason=owner.stop_reason))

    def review(self, snap, estimate, context, evaluation, decision, modifiers, next_step):
        data = scalar(decision)
        if estimate.valid:
            self.owner.progress.floor.coverage = estimate.coverage
        else:
            self.errors[estimate.invalid_reason or "invalid_snapshot"] += 1
        if not evaluation.valid:
            self.errors[evaluation.reason or "invalid_pricing"] += 1
        data.update(schema=VERSION, shadow=not self.owner.active, context=scalar(context),
                    estimate=scalar(estimate), windows=self.owner.progress.windows(),
                    inventory_step=snap.inventory_step, map_revision=snap.map_revision,
                    origin_xy=snap.origin_xy, yaw=snap.yaw, bids=scalar(snap.bids), capped_ids=list(snap.capped_ids),
                    solver=scalar(snap.solver_record), pending_count=snap.pending_count,
                    legs=scalar(evaluation.legs), stay_gain=evaluation.stay, unused_gain=evaluation.unused_gain,
                    priors=scalar(modifiers), next_review=next_step,
                    last_review=self.reviews[-1]["step"] if self.reviews else None,
                    unavailable_reason=estimate.invalid_reason or evaluation.reason,
                    rate_reason=None if estimate.Yall is not None else "no_search_samples",
                    fresh_reason=None if estimate.sample_count >= 2 else "insufficient_fresh_blocks")
        data["survey_due"] = self.owner.reviews.gate.survey_due
        data["coverage_reason"] = None if estimate.coverage is not None else estimate.invalid_reason or "no_mapped_area"
        data["portals"] = [dict(id=p.id, state=p.state.value, entry=p.entry, inspection_xy=p.inspection_xy,
                                floor_id=p.floor_id, direction=p.direction, destination=p.destination,
                                hit_steps=[e.step for e in p.evidence_keys], eta=p.reliability, cooldown=p.cooldown_until,
                                failures=p.failures, profile_step=p.last_geometry_step)
                           for p in self.owner.registry.on_floor(snap.floor_id)]
        data["closed"] = sorted(self.owner.state.closed)
        for g, row in zip(estimate.opportunities, data["estimate"]["opportunities"]):
            row.update(age=snap.step - g.first_step, unknown_cells=len(g.unknown),
                       uninspected_cells=len(g.known_uninspected))
        self.reviews.append(scalar(data))

    def _floor(self, floor):
        area = self.owner.policy.settings.map_resolution_m ** 2
        return dict(floor_id=floor.floor_id, epoch=floor.visit_epoch, elevation_m=floor.elevation_m,
                    status=floor.status.value, entry_step=floor.entry_step, local_actions=floor.local_actions,
                    orientation_actions=floor.orientation_actions, search_actions=floor.search_actions,
                    mapped_m2=len(floor.mapped) * area, inspected_m2=len(floor.inspected) * area,
                    ever_inspected_m2=len(floor.ever_inspected) * area, answered_m2=len(floor.answered) * area,
                    coverage=floor.coverage, first_target_step=floor.first_target_step,
                    gain_m2=sum(floor.gain_history), gain20_m2=sum(floor.gain_history[:20]) if len(floor.gain_history) >= 20 else None,
                    gain60_m2=sum(floor.gain_history[:60]) if len(floor.gain_history) >= 60 else None,
                    yield_m2_per_action=sum(floor.gain_history) / len(floor.gain_history) if floor.gain_history else None)

    def _transaction(self, tx):
        owner = self.owner
        data = scalar(tx)
        arrival = tx.destination_id is not None and tx.settled_step is not None
        status = ("arrived" if arrival else "retreated" if tx.settled_step is not None else
                  "safety_halt" if tx.phase == "SAFE_HALT" else "unfinished")
        visit = next((v for v in owner.history.visits if arrival and v.entry_step == tx.settled_step + 1
                      and v.floor_id == tx.destination_id), None)
        approach = next((a for a in owner.approaches if a["selected_step"] == tx.start_step and a["kind"] == "SWITCH"), {})
        phase = tx.phase_counts
        actual = dict(approach_actions=approach.get("actions", 0), align=approach.get("align", 0),
                      validation=approach.get("validation_actions", 0) - approach.get("align", 0),
                      flight=phase.get("TRAVERSE", 0), exit=phase.get("CONFIRM_DESTINATION", 0) + phase.get("EXIT", 0),
                      orientation=visit.orientation_actions if visit else 0, retreat=phase.get("RETREAT", 0))
        data.update(status=status, blocks=owner.blocks[tx.commit_step], turns=owner.turns[tx.commit_step],
                    quote=approach.get("quote"), entry_quote=approach.get("unspent"), actual=actual,
                    actual_actions=sum(actual.values()), remaining_on_landing=owner.state.T - tx.settled_step - 1 if arrival else None,
                    next_visit=self._floor(visit) if visit else None,
                    interrupted_by_budget=status == "unfinished" and owner.stop_reason == "last_step_stop")
        return data

    def episode(self):
        owner, s = self.owner, self.owner.state
        transitions = [self._transaction(t) for t in owner.motion.records]
        flights = [t for t in transitions if t["kind"] == "new"]
        portals = []
        if owner.registry:
            for p in owner.registry.portals.values():
                data = scalar(p)
                data.update(hit_steps=[hit.step for hit in p.evidence_keys], first_confirmed=self._seen.get(p.id),
                            blacklisted=p.failures >= owner.settings.recovery.failed_flights)
                portals.append(data)
        visits = [self._floor(f) for f in owner.history.visits]
        services = owner.perception
        samples = dict(owner.policy.telemetry.latencies)
        if services:
            samples.update(services.latencies)
        latencies = {k: dict(p50_ms=float(np.percentile(v, 50)), p95_ms=float(np.percentile(v, 95)))
                     for k, v in samples.items() if v}
        attempts = [e for e in owner.approaches if e["kind"] == "SWITCH"]
        summary = dict(confirmed_storeys=s.confirmed_count, useful_storeys=sum(v["search_actions"] >= 60 for v in visits),
                       deliberate_departures=sum(t["kind"] in ("new", "return") for t in transitions),
                       selected_approaches=len(attempts), aborted_approaches=sum(a["status"] != "committed" for a in attempts),
                       failed_flights=sum(t["status"] != "arrived" for t in flights),
                       verified_retreats=sum(t["status"] == "retreated" for t in transitions),
                       returns_used=s.returns_used, unauthorized_excursions=sum(t["kind"] == "accidental" for t in transitions),
                       safety_halts=int(owner.stop_reason == "SAFE_HALT"), stop_reason=owner.stop_reason,
                       budget_exhaustion_phase=getattr(owner, "budget_phase", None), episode_actions=owner.budget.total,
                       owner_actions=dict(owner.budget.owners), floors=visits, reviews=len(self.reviews),
                       service_counts=dict(services.counts) if services else {}, latency=latencies,
                       estimator_errors=dict(self.errors), transitions_completed=s.new_switches)
        for sign, name in ((1, "up"), (-1, "down")):
            summary[name + "_attempts"] = sum(t["direction"] == sign for t in flights)
            summary[name + "_arrivals"] = sum(t["direction"] == sign and t["status"] == "arrived" for t in flights)
        return scalar(dict(schema=VERSION, shadow=not owner.active, summary=summary, reviews=self.reviews,
                           transitions=transitions, portals=portals, approaches=owner.approaches,
                           frames=list(owner.history.frames.values()), evidence=self.evidence,
                           attempts=[dict(a, floor_id=f.floor_id, epoch=f.visit_epoch)
                                     for f in owner.history.visits for a in f.attempts if a["start"] >= f.entry_step],
                           events=self.events + (owner.registry.events if owner.registry else []),
                           archived_frontiers=owner.archived))
