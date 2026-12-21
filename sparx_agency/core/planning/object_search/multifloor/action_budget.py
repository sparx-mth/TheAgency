"""Clock and hard recovery circuit breaker, independent of wall and floor time."""
from __future__ import annotations

from collections import Counter
import math

import numpy as np

from sparx_agency.core.planning.objnav.errors import ObjNavInternalError
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction
from .records import EpisodeState
from .settings import VisualMultiFloorSettings


def ceil(value):
    return math.ceil(value - 1e-9)


def angle(a, b):
    return abs(math.atan2(math.sin(b - a), math.cos(b - a)))


def path_length_bends(trace, *, dimensions=2):
    """Measure along the polyline, not the chord, and compare half-metre bearings."""
    if len(trace) < 2:
        return 0., 0
    points = np.asarray(trace, dtype=float)[:, :dimensions]
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    length = float(arc[-1])
    samples = np.r_[np.arange(0., length - 1e-9, .5), length]
    dx, dy = (np.diff(np.interp(samples, arc, column)) for column in points.T[:2])
    headings = np.arctan2(dy, dx)
    return length, sum(angle(a, b) >= math.pi / 3 - 1e-9 for a, b in zip(headings, headings[1:]))


class ActionBudget:
    def __init__(self, state: EpisodeState, stride=.25, settings=VisualMultiFloorSettings(), physical=None):
        self.state, self.stride, self.settings = state, stride, settings
        self.owners = Counter()
        self.stopped = False
        self.retreat_limit = min(settings.recovery.retreat_actions, getattr(physical, "retreat_actions", 80))
        self.traversal_limit = min(settings.recovery.traversal_actions, getattr(physical, "transition_actions", 120))

    @property
    def total(self):
        return self.state.charged_through + 1

    def remaining(self):
        return self.state.T - self.total

    @property
    def available(self):
        return max(0, self.remaining() - self.settings.cost.closing_actions - 1)

    def check(self, step):
        if self.stopped or step != self.total or step >= self.state.T:
            raise ObjNavInternalError("visual action clock does not match the observation")

    def charge(self, step, owner, action):
        if step == self.state.charged_through:
            return False
        self.check(step)
        self.stopped = action == DiscreteAction.STOP
        if self.remaining() == 1 and not self.stopped:
            raise ObjNavInternalError("last action must be STOP")
        self.owners[owner] += 1
        self.state.charged_through = step
        self.state.t = step + 1
        return True

    def retreat_reserve(self, trace):
        length, bends = path_length_bends(trace)
        return max(12, ceil(1.5 * length / self.stride) + 10 + 2 * bends)

    def can_advance(self, reserve):
        return reserve <= self.retreat_limit and self.remaining() - 2 >= reserve

    def outbound_limit(self, quote, returning=False):
        scheduler = self.settings.scheduler
        minimum = scheduler.return_search if returning else scheduler.min_search
        return min(self.traversal_limit, quote.flight + quote.exit + quote.buffer,
                   self.available - quote.prefix_actions - quote.approach_actions - quote.align
                   - quote.validation - quote.orientation - minimum)

    def can_start(self, quote, reserve, returning=False):
        return (quote.feasible and reserve <= self.retreat_limit
                and self.remaining() - quote.prefix_actions - quote.approach_actions - 1 > reserve + 1
                and self.outbound_limit(quote, returning) >= quote.flight + quote.exit)
