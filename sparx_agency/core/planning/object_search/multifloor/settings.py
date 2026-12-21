"""Versioned visual-storey treatment. Distances in metres, durations in emitted actions."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math

VERSION = "visual-multifloor/v1"


class _Parameters:
    def __post_init__(self):
        for item in fields(self):
            value = getattr(self, item.name)
            if type(item.default) is int:
                if type(value) is not int or value < 1:
                    raise ValueError("%s must be a positive integer" % item.name)
            elif type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("%s must be finite and non-negative" % item.name)
            if item.name.endswith("_fraction") and value > 1:
                raise ValueError("%s must be in [0,1]" % item.name)


@dataclass(frozen=True)
class EstimatorSettings(_Parameters):
    short_window: int = 20
    long_window: int = 60
    block_actions: int = 20
    fresh_blocks: int = 16
    conversion_samples: int = 32
    range_m: float = 4.0
    overlap_fraction: float = .5
    group_distance_m: float = 1.
    group_angle_deg: float = 30.
    progress_m: float = .10
    attempt_actions: int = 30
    sample_area_m2: float = .25
    new_area_m2: float = .50
    classified_fraction: float = .10
    continuation_fraction: float = .5

    def __post_init__(self):
        super().__post_init__()
        if (self.short_window > self.long_window or not 0 < self.range_m <= 4 or self.continuation_fraction > .5
                or not 0 < self.group_angle_deg <= 180 or not self.sample_area_m2 or not self.overlap_fraction):
            raise ValueError("invalid estimator windows, range, grouping or area bounds")


@dataclass(frozen=True)
class CostSettings(_Parameters):
    closing_actions: int = 20
    look_actions: int = 3
    align_actions: int = 5
    validation_actions: int = 5
    descent_actions: int = 2
    flight_actions: int = 35
    flight_factor: float = 1.35
    bend_actions: int = 5
    exit_extra_actions: int = 2
    buffer_fraction: float = .15
    buffer_actions: int = 6
    failure_actions: int = 4
    down_buffer_actions: int = 3
    approach_limit: int = 60
    approach_slack: int = 12


@dataclass(frozen=True)
class SchedulerSettings(_Parameters):
    min_search: int = 60
    desired_search: int = 200
    return_search: int = 80
    min_dwell: int = 20
    speculative_dwell: int = 40
    review_actions: int = 10
    urgent_actions: int = 5
    vote_min_actions: int = 8
    vote_max_actions: int = 24
    survey_actions: int = 16
    protected_fraction: float = .70
    protected_quality_fraction: float = .50
    protected_area_m2: float = 1.
    exhaustion_m2: float = 1.
    return_area_m2: float = 10.
    reliability_fraction: float = .65

    def __post_init__(self):
        super().__post_init__()
        if (not 60 <= self.min_search <= self.desired_search or self.return_search < max(self.min_search, 80)
                or not 20 <= self.min_dwell <= self.speculative_dwell or self.urgent_actions > self.review_actions
                or not 8 <= self.vote_min_actions <= self.vote_max_actions <= 24 or self.survey_actions > 16):
            raise ValueError("invalid scheduler thresholds or limits")


@dataclass(frozen=True)
class InspectionSettings(_Parameters):
    history_actions: int = 100
    recent_actions: int = 6
    independent_m: float = .25
    independent_deg: float = 30.
    box_fraction: float = .60
    class_fraction: float = .80
    grid_m: float = .05
    min_component_cells: int = 10
    pixel_threshold: int = 20
    upper_pixels: int = 50
    entry_radius_m: float = .65
    near_m: float = 2.
    cooldown_actions: int = 24
    scan_actions: int = 12
    detour_actions: int = 16
    per_portal: int = 2
    per_visit: int = 3

    def __post_init__(self):
        super().__post_init__()
        if (not .6 <= self.box_fraction <= self.class_fraction or self.recent_actions > self.history_actions
                or self.grid_m != .05 or self.near_m < .5 or not self.independent_m or not self.independent_deg
                or self.scan_actions > 12 or self.per_portal > 2 or self.per_visit > 3):
            raise ValueError("invalid inspection geometry, confidence or limits")


@dataclass(frozen=True)
class RecoverySettings(_Parameters):
    traversal_actions: int = 120
    retreat_actions: int = 80
    stall_actions: int = 30
    retreat_blocked: int = 6
    failed_flights: int = 2
    guide_m: float = .80
    plateau_m: float = .12
    wrong_direction_m: float = .30
    progress_rise_m: float = .10
    progress_path_m: float = .25

    def __post_init__(self):
        super().__post_init__()
        if any(getattr(self, f.name) > f.default for f in fields(self)) or not self.guide_m:
            raise ValueError("visual recovery cannot exceed the v1 limits")


@dataclass(frozen=True)
class VisualMultiFloorSettings:
    mode: str = "off"
    strategy: str = "terminal"
    priors: str = "none"
    allow_return: bool = False
    max_floors: int = 3
    max_new_switches: int = 2
    max_returns: int = 1
    estimator: EstimatorSettings = EstimatorSettings()
    cost: CostSettings = CostSettings()
    scheduler: SchedulerSettings = SchedulerSettings()
    inspection: InspectionSettings = InspectionSettings()
    recovery: RecoverySettings = RecoverySettings()

    def __post_init__(self):
        if self.mode not in ("off", "shadow", "active"):
            raise ValueError("unknown visual_multifloor mode")
        if self.strategy not in ("fixed200", "exhaustion", "geometric", "semantic", "terminal"):
            raise ValueError("unknown visual_multifloor strategy")
        if self.priors not in ("none", "ascent_floor", "ascent_room", "ascent_both"):
            raise ValueError("unknown visual_multifloor priors")
        if type(self.allow_return) is not bool:
            raise ValueError("allow_return must be boolean")
        if ((self.priors != "none" or self.allow_return) and self.strategy != "terminal"
                or self.allow_return and (self.priors != "none" or not self.max_returns)):
            raise ValueError("priors and return are separate terminal comparisons")
        for name, cap in (("max_floors", 3), ("max_new_switches", 2), ("max_returns", 1)):
            n = getattr(self, name)
            if type(n) is not int or not int(name == "max_floors") <= n <= cap:
                raise ValueError("invalid %s" % name)
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(item.default, _Parameters):
                if isinstance(value, dict):
                    value = type(item.default)(**value)
                    object.__setattr__(self, item.name, value)
                if type(value) is not type(item.default):
                    raise ValueError("invalid visual_multifloor.%s" % item.name)
            if self.mode == "off" and value != item.default:
                raise ValueError("visual overrides require active or shadow mode")

    @property
    def enabled(self):
        return self.mode != "off"

    @property
    def room_prior(self):
        return self.priors in ("ascent_room", "ascent_both")

    @property
    def floor_prior(self):
        return self.priors in ("ascent_floor", "ascent_both")

    def configuration(self):
        return dict(asdict(self), version=VERSION)
