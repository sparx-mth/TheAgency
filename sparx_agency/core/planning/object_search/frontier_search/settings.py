"""Frontier scoring and routing lifecycle configuration."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from sparx_agency.core.planning.exploration.frontier_partitions import PARTITIONS

VIEW_TARGET = 3


@dataclass(frozen=True)
class LifecycleSettings:
    """Score each anchored ID once unless cumulative views or gain-based upgrades are explicitly selected."""

    mode: str = "anchor"
    strip_m: float = 0.30
    discovered_share: float = 0.75
    weak_score: float = 0.35
    weak_through: float = 0.10
    score_gain: float = 0.15
    through_gain: float = 0.20
    max_scores: int = 2
    max_upgrade_attempts: int = 2
    route_probability_floor: float = 0.0
    view_cap: int = VIEW_TARGET
    discovery_range_m: float = 2.0
    challenge_range_m: float = 3.0
    challenge_interval_steps: int = 4
    challenge_margin: float = 0.20  # relative improvement in probability per metre before asking RPT*
    commitment: str = "rigid"
    micro_frontier_pruning: bool = False  # bounded, shallow or thin unknown; see exploration/frontier_gaps.py
    partition: str = "baseline"

    def __post_init__(self):
        if type(self.micro_frontier_pruning) is not bool:
            raise ValueError("micro_frontier_pruning must be a boolean")
        if self.partition not in PARTITIONS:
            raise ValueError('unknown frontier partition %r; choose from %s' % (self.partition, ', '.join(PARTITIONS)))
        if self.mode == 'legacy' and self.partition != 'baseline':
            raise ValueError('legacy moving IDs require the baseline merge; use anchored IDs for any other partition')
        if self.commitment not in ("rigid", "softened"):
            raise ValueError("unknown frontier commitment: %r" % self.commitment)
        if self.mode not in ("legacy", "anchor", "upgrade", "three_view"):
            raise ValueError("unknown visual frontier lifecycle: %r" % self.mode)
        if type(self.view_cap) is not int or not 1 <= self.view_cap <= VIEW_TARGET:
            raise ValueError("view_cap must be an integer from 1 to %d" % VIEW_TARGET)
        if self.mode != "three_view" and self.view_cap != VIEW_TARGET:
            raise ValueError("view_cap is only configurable for cumulative three_view scoring")
        if not math.isfinite(self.strip_m) or self.strip_m <= 0:
            raise ValueError("strip_m must be positive and finite")
        for key in ('discovery_range_m', 'challenge_range_m', 'challenge_margin'):
            value = getattr(self, key)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{key} must be positive and finite')
        if type(self.challenge_interval_steps) is not int or self.challenge_interval_steps < 1:
            raise ValueError('challenge_interval_steps must be a positive integer')
        for key in ("discovered_share", "weak_score", "weak_through", "score_gain", "through_gain"):
            if not 0 < getattr(self, key) <= 1:
                raise ValueError("%s must be in (0, 1]" % key)
        if type(self.max_scores) is not int or not 1 <= self.max_scores <= 3:
            raise ValueError("max_scores must be 1, 2 or 3")
        if type(self.max_upgrade_attempts) is not int or not 1 <= self.max_upgrade_attempts <= 3:
            raise ValueError("max_upgrade_attempts must be 1, 2 or 3")
        if (isinstance(self.route_probability_floor, bool) or not 0 <= self.route_probability_floor < 1
                or (self.mode == 'legacy' and self.route_probability_floor != 0)):
            raise ValueError('route_probability_floor must be in [0, 1) and zero for the pristine legacy ablation')

    @property
    def softened(self) -> bool:
        return self.commitment == "softened"

    def routing_probability(self, raw):
        """Only for a scored candidate; never create a prior for a pending or retired opening."""
        f = self.route_probability_floor
        return f + (1.0 - f) * raw if f else raw

    def limit_views(self, settings):
        """Bound initial and later submissions without changing ranking or geometric thresholds."""
        if self.mode == "three_view" and settings.max_frames > self.view_cap:
            return replace(settings, max_frames=self.view_cap)
        return settings
