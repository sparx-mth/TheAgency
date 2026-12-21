"""Distance-only metric copy and terminal alternatives. This module never invokes the tour solver."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from typing import Optional, Tuple

from sparx_agency.core.planning.exploration.room_costs import build_instance
from .floor_potential import fresh_gain
from .records import Key, Option

DEPOT = ("depot", -1)


class PricingError(ValueError):
    """A stale or displaced physical goal cannot be priced as if it were the requested stand."""


class Metric:
    def __init__(self, snap, goals, leaves=None):
        world = snap.guarded_world
        self.keys = tuple(goals)
        self.index = {}
        self.matrix = None
        if not self.keys:
            return
        if snap.cost is None or snap.depot_cell is None:
            raise PricingError("missing_depot")
        physical = dict(enumerate(goals.values()))
        for point in physical.values():
            x, y = world.world_to_grid(*point)
            if (not world.in_bounds(x, y) or not world.is_free(x, y) or not math.isfinite(snap.cost[y, x])
                    or not math.isfinite(snap.distance_m[y, x])):
                raise PricingError("blocked_stand")
        leaf_m = {i: leaves[key] for i, key in enumerate(self.keys) if leaves and key in leaves}
        instance, dropped = build_instance(world, snap.cost, physical, dict.fromkeys(physical, 0.),
                                           depot_xy=snap.origin_xy, cruise_speed_mps=0., preferred_cost=snap.preferred_cost,
                                           leaves=leaf_m, search_time_s=0., frontier_weight=0.)
        if dropped or instance.index_to_pid[instance.depot] != -1 or len(instance.nodes) != len(goals) + 1:
            raise PricingError("dropped_or_substituted")
        for i, node in enumerate(instance.nodes):
            if node.pid == -1:
                if node.cell != snap.depot_cell:
                    raise PricingError("displaced_depot")
                self.index[DEPOT] = i
            else:
                if node.snapped or node.cell != world.world_to_grid(*physical[node.pid]):
                    raise PricingError("displaced_stand")
                self.index[self.keys[node.pid]] = i
        self.matrix = instance.C

    def distance(self, start, end):
        return float(self.matrix[self.index[start], self.index[end]])


@dataclass(frozen=True)
class Leg:
    key: Key
    group_id: Optional[int]
    metres: float
    actions: int
    end: int
    yaw: float
    gain: float
    cumulative: float


@dataclass(frozen=True)
class Evaluation:
    options: Tuple[Option, ...]
    legs: Tuple[Leg, ...]
    stay: float
    route_gain: float
    unused_gain: float
    valid: bool = True
    reason: Optional[str] = None


def _gain_at(legs, budget):
    earned = 0.
    for leg in legs:
        if leg.end > budget:
            return earned + leg.gain * max(0., 1. - (leg.end - budget) / leg.actions)
        earned = leg.cumulative
    return earned


def _stand(snap, portal):
    if portal.entry is None:
        return None
    x, y = snap.guarded_world.world_to_grid(*portal.entry[:2])
    if (not snap.guarded_world.in_bounds(x, y) or not snap.guarded_world.is_free(x, y)
            or not snap.raw_world.is_free(x, y) or not math.isfinite(snap.cost[y, x])
            or not math.isfinite(snap.distance_m[y, x])):
        return None
    return x, y


class TerminalOptions:
    def __init__(self, estimator):
        self.cost = estimator

    def _schedule(self, snap, estimate, entries, leaves, low=False):
        bids = {b.key: b for b in snap.bids if b.admissible and b.d_m is not None}
        ordered = [("visual", i) for i in snap.ordered_ids]
        if len(set(ordered)) != len(ordered) or any(k not in bids or bids[k].raw_p is None for k in ordered):
            raise PricingError("stale_order")
        owners = {key: g for g in estimate.opportunities for key in g.member_keys}
        tail = [g.representative for g in estimate.opportunities if set(ordered).isdisjoint(g.member_keys)]
        keys = ordered + tail
        if any(k not in bids for k in tail):
            raise PricingError("stale_tail")
        # The real prefix sees only its own unaugmented closure, including other live scored stands.
        local = Metric(snap, {k: b.xy for k, b in bids.items() if k[0] == "visual" and b.raw_p is not None}) if ordered else None
        goals = {k: bids[k].xy for k in keys if k[0] != "squeeze"}
        metric = Metric(snap, {**goals, **entries}, leaves)
        previous, xy, yaw, elapsed, gain = DEPOT, snap.origin_xy, snap.yaw, 0, 0.
        used, legs = set(), []
        for i, key in enumerate(keys):
            bid = bids[key]
            if "squeeze" in (key[0], previous[0]):
                d = math.dist(xy, bid.xy)
                if previous == DEPOT:
                    d = bid.d_m
                elif key[0] == previous[0]:
                    d = max(d, abs(bid.d_m - bids[previous].d_m))
            else:
                d = (local if i < len(ordered) else metric).distance(previous, key)
            actions, yaw = self.cost.travel(d, xy, bid.xy, yaw)
            actions += self.cost.cfg.look_actions
            elapsed += actions
            g, value = owners.get(key), 0.
            if g and g.group_id not in used:
                value = g.low_gain if low else g.high_gain
                used.add(g.group_id)
            gain += value
            legs.append(Leg(key, g.group_id if g else None, d, actions, elapsed, yaw, value, gain))
            previous, xy = key, bid.xy
        return tuple(legs), metric, bids

    def evaluate(self, snap, estimate, portals, budget, *, returning=(), residual=None, floor_factor=None,
                 unspent=None, omit_unused=False, eligible_ids=None):
        if not snap.valid or not estimate.valid or snap.inventory_step != snap.step:
            return Evaluation((), (), 0., 0., 0., False, "invalid_snapshot")
        entries, leaves, cells = {}, {}, {}
        for portal in portals:
            cell = _stand(snap, portal)
            if cell is not None:
                key = ("portal", portal.id)
                entries[key], leaves[key], cells[key] = portal.entry[:2], self.cost.leaf(portal), cell
        try:
            legs, metric, bids = self._schedule(snap, estimate, entries, leaves)
        except PricingError as exc:
            return Evaluation((), (), 0., 0., 0., False, str(exc))
        B = budget.available
        route = _gain_at(legs, B)
        left = max(0, B - (legs[-1].end if legs else 0))
        rates = [v for v in (estimate.Y20, estimate.Y60, estimate.Yall, estimate.fresh_high) if v is not None]
        unused = 0. if omit_unused or not left else min(estimate.unused_m2, left * max(rates)) if rates else estimate.unused_m2
        stay = route + unused
        options = []
        scheduler = self.cost.settings.scheduler
        for k in range(len(snap.ordered_ids) + 1):
            previous = legs[k-1] if k else None
            elapsed = previous.end if k else 0
            if elapsed > B:
                break
            start, yaw = (previous.key, previous.yaw) if k else (DEPOT, snap.yaw)
            xy = bids[start].xy if k else snap.origin_xy
            for portal in portals:
                key = ("portal", portal.id)
                d = metric.distance(start, key) - leaves[key] if key in entries else None
                back = portal.id in returning
                minimum = scheduler.return_search if back else scheduler.min_search
                quote = self.cost.quote(portal, d, xy, yaw, snap.step, budget.state.T, k=k, prefix_actions=elapsed,
                                        from_id=start[1] if k else None, entry_cell=cells.get(key), minimum=minimum,
                                        **((unspent or {}).get(portal.id, {}) if not k else {}))
                value = None
                if quote.feasible and (eligible_ids is None or portal.id in eligible_ids):
                    if back:
                        if not k and residual is not None:
                            value = residual(portal, quote.H)
                    else:
                        value = fresh_gain(estimate.fresh_low, estimate.sample_count, quote.H)
                        if value is not None and floor_factor is not None:
                            value *= floor_factor(portal)
                options.append(Option(**asdict(quote), gain_prefix=previous.cumulative if k else 0.,
                                      gain_stay=stay, gain_destination=value, eta=portal.reliability,
                                      kind="return" if back else "new"))
        return Evaluation(tuple(options), legs, stay, route, unused)

    def residual(self, snap, estimate, edge_path, horizon):
        """Reprice the frozen residual from the recorded source exit. No fresh-floor or prior bonus."""
        if not snap or not estimate or not snap.valid or not edge_path:
            return None
        worthy = [g for g in estimate.opportunities if not g.attempts and (g.p or 0.) >= .5
                  and min(1., g.quality or 0.) * (.5 + .5 * min(1., g.through or 0.)) >= .5]
        if not worthy or sum(g.low_gain for g in worthy) < self.cost.settings.scheduler.return_area_m2:
            return None
        xy = edge_path[-1][:2]
        cell = snap.guarded_world.world_to_grid(*xy)
        if not snap.guarded_world.in_bounds(*cell) or not math.isfinite(snap.cost[cell[1], cell[0]]):
            return None
        yaw = snap.yaw
        if len(edge_path) > 1:
            yaw = math.atan2(xy[1] - edge_path[-2][1], xy[0] - edge_path[-2][0])
        start = replace(snap, origin_xy=xy, depot_cell=cell, yaw=yaw)
        try:
            legs, _, _ = self._schedule(start, estimate, {}, {}, low=True)
        except PricingError:
            return None
        return .5 * _gain_at(legs, horizon)
