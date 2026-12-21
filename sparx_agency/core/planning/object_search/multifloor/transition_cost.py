"""Physical floor distance and one-way stair overhead, with a separate conservative buffer."""
from __future__ import annotations

import math

from sparx_agency.core.localization.floor_atlas import MultiFloorParams
from .action_budget import angle, ceil, path_length_bends
from .records import TransitionQuote
from .settings import VisualMultiFloorSettings


class TransitionCostEstimator:
    def __init__(self, spec, orientation=10, settings=VisualMultiFloorSettings(), physical=MultiFloorParams()):
        self.stride, self.turn = spec.forward_step_m, spec.turn_angle_rad
        self.orientation, self.settings, self.physical = orientation, settings, physical
        self.cfg = settings.cost

    def travel(self, distance, start, end, yaw):
        if math.dist(start, end) <= 1e-9:
            return ceil(distance / self.stride), yaw
        heading = math.atan2(end[1] - start[1], end[0] - start[0])
        return ceil(distance / self.stride) + ceil(angle(yaw, heading) / self.turn), heading

    def components(self, portal, align=None, validation=None):
        cfg = self.cfg
        guide = portal.path
        length, bends = path_length_bends(guide, dimensions=3)
        minimum = portal.previous_flight_actions if portal.edge_id is not None else cfg.flight_actions
        flight = max(minimum, ceil(cfg.flight_factor * length / self.stride)) + cfg.bend_actions * bool(bends)
        return (cfg.align_actions if align is None else align,
                cfg.validation_actions + cfg.descent_actions * (portal.direction < 0) if validation is None else validation,
                flight, ceil(self.physical.exit_distance_m / self.stride) + cfg.exit_extra_actions, self.orientation)

    def leaf(self, portal):
        return self.stride * sum(self.components(portal))

    def quote(self, portal, d_floor_m, origin, yaw, step, total, *, k=0, from_id=None, prefix_actions=0,
              entry_cell=None, align=None, validation=None, exact_actions=0, minimum=None):
        cfg, scheduler = self.cfg, self.settings.scheduler
        xy = portal.entry[:2] if portal.entry is not None else None
        parts = self.components(portal, align, validation)
        leaf = self.stride * sum(parts)
        fields = dict(portal_id=portal.id, direction=portal.direction, k=k, from_id=from_id, entry_cell=entry_cell,
                      entry_xy=xy, prefix_actions=prefix_actions, align=parts[0], validation=parts[1],
                      flight=parts[2], exit=parts[3], orientation=parts[4], leaf_m=leaf)
        if xy is None or d_floor_m is None or not math.isfinite(d_floor_m) or d_floor_m < -1e-9:
            return TransitionQuote(**fields, veto="no_usable_entry")
        d_floor_m = max(0., d_floor_m)
        approach = 0 if math.dist(origin, xy) <= .25 + 1e-9 else self.travel(d_floor_m, origin, xy, yaw)[0]
        approach = max(approach, exact_actions)
        nominal = approach + sum(parts)
        buffer = (max(cfg.buffer_actions, ceil(cfg.buffer_fraction * nominal)) + portal.failures * cfg.failure_actions
                  + (portal.direction < 0) * cfg.down_buffer_actions)
        upper = nominal + buffer
        horizon = max(0, total - step - cfg.closing_actions - 1) - prefix_actions - upper
        minimum = scheduler.min_search if minimum is None else minimum
        baseline = total - cfg.closing_actions - 1 - upper
        too_long = parts[2] + parts[3] > min(self.physical.transition_actions, self.settings.recovery.traversal_actions)
        veto = "budget" if horizon < minimum or approach > cfg.approach_limit or too_long else None
        return TransitionQuote(**fields, d_floor_m=d_floor_m, terminal_m=d_floor_m + leaf, approach_actions=approach,
                               buffer=buffer, expected_actions=nominal, upper_actions=upper, H=horizon,
                               t_preferred=baseline - scheduler.desired_search, t_latest=baseline - minimum,
                               feasible=veto is None, veto=veto)
