"""Visit-local inspection yield, attributed to the previous emitted motion."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import math

import numpy as np

from sparx_agency.core.planning.objnav.types.actions import DiscreteAction
from .records import CellSet, EpisodeState, FloorState, Opportunity, PlanningSnapshot
from .settings import EstimatorSettings


def indices(mask):
    return frozenset(np.flatnonzero(mask).tolist())


def quantiles(samples):
    return tuple(map(float, np.quantile(samples, (.25, .5, .75))))


@dataclass
class _Attempt:
    group: Opportunity
    start_fans: CellSet
    inspected: CellSet
    start_step: int
    best: float
    progress_at: int
    classified: CellSet = frozenset()
    refused: int = 0


class FloorProgress:
    def __init__(self, episode: EpisodeState, floor: FloorState, settings=EstimatorSettings()):
        self.episode, self.floor, self.settings = episode, floor, settings
        self.last_step = self.last_charge = -1
        self.pending = self.attempt = None
        self.gain = 0.
        self.last_answered = False
        self.last_group_action = self.last_progress_action = -100
        self._fresh_start = self._fresh_block = False
        self._seen_bins, self.events = set(), []
        self._last_yaw = None
        self._counters = Counter()
        self._credited = None
        self.next_group = max((g.group_id for g in floor.groups), default=-1) + 1

    def charge(self, step, owner, action):
        if step == self.last_charge:
            return
        if step < self.last_charge:
            raise ValueError("visit charge regressed")
        self.last_charge = step
        self.floor.local_actions += 1
        self.pending = None
        if action == DiscreteAction.STOP or owner not in ("search", "glance", "survey", "footing"):
            return
        self.floor.search_actions += 1
        if self.last_step == step:
            self.pending = step
        if (self.floor.search_actions - 1) % self.settings.block_actions == 0:
            self._fresh_block = self.floor.search_actions <= 2 * self.settings.block_actions or self._fresh_start
        self._fresh_start = False

    def refused(self):
        self._counters["refusals"] += 1
        if self.attempt is not None:
            self.attempt.refused += 1

    def observe(self, snap: PlanningSnapshot, answered, seen=None):
        f = self.floor
        if (snap.step < self.last_step or snap.epoch != f.visit_epoch or snap.floor_id != f.floor_id
                or snap.inventory_step != snap.step or not snap.valid or snap.observed is None):
            self._fresh_block = False
            self.pending = None
            self.gain = 0.
            self.last_answered = False
            return None
        if snap.step == self.last_step:
            return self.gain
        self._credited = None
        raw, world = snap.raw_world, snap.guarded_world
        area = raw.resolution ** 2
        free = (raw.grid == raw.values.free) & (world.grid == world.values.free) & np.isfinite(snap.distance_m)
        f.mapped, f.inspected = indices(free), indices(free & snap.observed)
        new = f.inspected - f.ever_inspected
        self.gain = len(new) * area if self.last_step == snap.step - 1 and self.last_step >= 0 else 0.
        f.ever_inspected |= f.inspected
        self.last_answered = answered
        if answered and seen is not None:
            f.answered |= indices(free & seen)
        if self.attempt and snap.measured is not None:
            self.attempt.classified |= indices(snap.measured) & self.attempt.group.unknown
        if self.pending == snap.step - 1:
            f.gain_history.append(self.gain)
            block = self.settings.block_actions
            if f.search_actions % block == 0 and self._fresh_block and len(f.gain_history) >= block:
                rate = sum(f.gain_history[-block:]) / block
                f.yield_samples.append(rate)
                self.episode.samples.append(rate)
                del self.episode.samples[:-self.settings.fresh_blocks]
            key = tuple(math.floor(x / .5) for x in snap.origin_xy)
            self._counters["revisits"] += key in self._seen_bins
            self._seen_bins.add(key)
            self._counters["unchanged"] += not new
            self._counters["answered"] += int(answered)
            if self._last_yaw is not None:
                self._counters["reversals"] += math.cos(snap.yaw - self._last_yaw) < 0
            self._last_yaw = snap.yaw
            self._counters["gain_m2"] = self.gain
            for index in new:
                y, x = divmod(index, raw.width)
                u, v = raw.grid_to_world(x, y)
                a = math.atan2(v - snap.origin_xy[1], u - snap.origin_xy[0])
                self._counters["sector_%d" % int(a % math.tau * 8 / math.tau)] += area
            self.events.append(self._counters)
            self._credited = self._counters
            self._counters = Counter()
        elif self.pending is not None:
            self._fresh_block = False
        self.pending, self.last_step = None, snap.step
        f.frame_steps.append(snap.step)
        return self.gain

    def update_groups(self, estimate):
        if not estimate.valid:
            return
        f = self.floor
        f.groups = estimate.opportunities
        self.next_group = max(self.next_group, max((g.group_id + 1 for g in f.groups), default=0))
        if estimate.new_groups:
            self.last_group_action = f.search_actions
            if self._credited is not None:
                self._credited["new_groups"] += len(estimate.new_groups)

    def retirements(self, tracks):
        if self._credited is not None:
            self._credited.update(t.reason for t in tracks)

    def start_attempt(self, group, remaining_m):
        if self.attempt is not None:
            if group.group_id == self.attempt.group.group_id:
                self.route_progress(remaining_m)
                return
            self.finish_attempt("interrupted")
        f = self.floor
        union = frozenset().union(*(g.unknown for g in f.groups))
        self.attempt = _Attempt(group, union, f.ever_inspected, self.last_step, remaining_m, f.search_actions)
        self._fresh_start = not group.attempts and group.unique_unknown_m2 >= 1.

    def route_progress(self, remaining_m):
        a = self.attempt
        if a and remaining_m <= a.best - self.settings.progress_m + 1e-9:
            a.best = remaining_m
            a.progress_at = self.last_progress_action = self.floor.search_actions
            if self._credited is not None:
                self._credited["progress"] += 1

    @property
    def stalled_attempt(self):
        return (self.attempt is not None and
                self.floor.search_actions - self.attempt.progress_at >= self.settings.attempt_actions)

    def finish_attempt(self, reason, *, resolution=.1, viewed=False):
        a, self.attempt = self.attempt, None
        if a is None or reason in ("interrupted", "service_failure", "target", "inspection"):
            return
        f, cfg, g = self.floor, self.settings, a.group
        area = resolution ** 2
        resolved = len(a.classified)
        gained = len((f.ever_inspected - a.inspected) & (g.unknown | g.known_uninspected)) * area
        successors = [other for other in f.groups if not other.birth_faces & g.birth_faces]
        new = frozenset().union(*(o.unknown for o in successors)) - a.start_fans
        failed = ((gained < cfg.sample_area_m2 and len(new) * area < cfg.new_area_m2
                   and resolved <= cfg.classified_fraction * len(g.unknown)) or a.refused >= 2)
        if viewed and resolved and resolved * area >= cfg.sample_area_m2:
            near = frozenset().union(*(o.unknown for o in successors if (o.sector - g.sector) % 8 in (0, 1, 7)))
            self.episode.conversions.append(len(a.classified & f.mapped) / resolved)
            self.episode.continuations.append(min(1., len(near - a.start_fans) * area /
                                                  max(cfg.sample_area_m2, len(g.unknown) * area)))
            del self.episode.conversions[:-cfg.conversion_samples]
            del self.episode.continuations[:-cfg.conversion_samples]
        f.attempts.append(dict(group_id=g.group_id, step=self.last_step, start=a.start_step, reason=reason,
                               failed=failed, inspected_m2=gained, resolved=resolved, successor_m2=len(new) * area,
                               predicted_m2=g.unique_m2, predicted_eq_m2=g.gain_eq_m2, viewed=viewed))
        if self._credited is not None:
            self._credited["attempts_" + reason] += 1
        f.groups = tuple(replace(o, failures=o.failures + 1 if failed else 0, attempts=o.attempts + 1,
                                 last_gain_step=o.last_gain_step if failed else self.last_step)
                         if o.group_id == g.group_id or o.birth_faces & g.birth_faces else o for o in f.groups)

    def snapshot(self):
        cfg, gains = self.settings, self.floor.gain_history

        def rate(n):
            sample = gains[-n:]
            return sum(sample) / len(sample) if sample else None

        short, long, all_rate = rate(cfg.short_window), rate(cfg.long_window), rate(len(gains))
        low, central, high = quantiles(self.episode.samples) if self.episode.samples else (None,) * 3
        stalled = (len(gains) >= cfg.short_window and short < max(.02, .25 * all_rate)
                   and long < max(.04, .50 * all_rate)
                   and self.floor.search_actions - self.last_group_action >= cfg.short_window)
        return dict(Y20=short, Y60=long, Yall=all_rate, fresh_low=low, fresh=central, fresh_high=high,
                    sample_count=len(self.episode.samples), stalled=stalled)

    def windows(self):
        return {str(n): dict(sum(self.events[-n:], Counter()))
                for n in (self.settings.short_window, self.settings.long_window)}
