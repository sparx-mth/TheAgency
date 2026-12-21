"""Visual floor records. Only episode, visit, portal and in-progress transaction owners mutate."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np

from sparx_agency.core.planning.environment import OccupancyGrid2D
from sparx_agency.core.planning.exploration.rpt_room_solver import SolveRecord

XY = Tuple[float, float]
XYZ = Tuple[float, float, float]
Cell = Tuple[int, int]
CellSet = FrozenSet[int]
Key = Tuple[str, int]
Interval = Tuple[Optional[float], Optional[float]]


class FloorStatus(str, Enum):
    PROVISIONAL = "PROVISIONAL"
    ACTIVE = "ACTIVE"
    ABANDONED = "ABANDONED"
    EXHAUSTED = "EXHAUSTED"


class PortalState(str, Enum):
    HYPOTHESIS = "HYPOTHESIS"
    INSPECTING = "INSPECTING"
    CONFIRMED = "CONFIRMED"
    AVAILABLE = "AVAILABLE"
    SELECTED = "SELECTED"
    APPROACHING = "APPROACHING"
    VALIDATING = "VALIDATING"
    TRAVERSING = "TRAVERSING"
    COMPLETED = "COMPLETED"
    RETREATING = "RETREATING"
    COOLDOWN = "COOLDOWN"
    REJECTED = "REJECTED"
    SAFE_HALT = "SAFE_HALT"


@dataclass(frozen=True)
class FrameTag:
    step: int
    name: str
    floor_id: Optional[int]
    epoch: int
    kind: str
    eligible: bool
    detector_answered: bool


@dataclass(frozen=True)
class FrontierBid:
    floor_id: int
    node_id: int
    cell: Cell
    xy: XY
    anchor_xy: XY
    member_indices: CellSet
    status: str = "pending"
    visited: bool = False
    retry_blocked: bool = False
    admissible: bool = True
    raw_p: Optional[float] = None
    route_p: Optional[float] = None
    quality: Optional[float] = None
    through: Optional[float] = None
    frame_names: Tuple[str, ...] = ()
    score_step: Optional[int] = None
    d_m: Optional[float] = None
    source: str = "visual"
    birth_faces: CellSet = frozenset()

    @property
    def key(self):
        return self.source, self.node_id

    @property
    def q(self):
        return min(1., max(0., self.quality or 0.)) * (.5 + .5 * min(1., max(0., self.through or 0.)))


@dataclass(frozen=True)
class PlanningSnapshot:
    step: int
    epoch: int
    map_revision: int
    floor_id: int
    origin_xy: XY
    yaw: float
    raw_world: OccupancyGrid2D
    guarded_world: OccupancyGrid2D
    resolved: Optional[np.ndarray]
    observed: Optional[np.ndarray]
    distance_m: Optional[np.ndarray]
    inventory_step: int
    bids: Tuple[FrontierBid, ...] = ()
    ordered_ids: Tuple[int, ...] = ()
    capped_ids: Tuple[int, ...] = ()
    solver_source: str = ""
    route_source: str = ""
    status: str = ""
    guarantee: str = ""
    committed_id: Optional[int] = None
    pending_count: int = 0
    valid: bool = True
    invalid_reason: Optional[str] = None
    raw_count: int = 0
    solver_record: Optional[SolveRecord] = None
    cost: Optional[np.ndarray] = None
    preferred_cost: Optional[np.ndarray] = None
    measured: Optional[np.ndarray] = None
    depot_cell: Optional[Cell] = None
    max_depth_m: float = 5.

    @property
    def trusted_order(self):
        return (bool(self.ordered_ids) and self.solver_source == "rpt_star" and self.route_source == "search"
                and self.status == "solved" and len(set(self.ordered_ids)) == len(self.ordered_ids))


@dataclass(frozen=True)
class Opportunity:
    group_id: int
    member_keys: Tuple[Key, ...]
    anchor_xy: XY
    heading: float
    sector: int
    unknown: CellSet
    known_uninspected: CellSet
    width_m: Optional[float] = None
    depth_m: Optional[float] = None
    far_share: float = 0.
    quality: Optional[float] = None
    through: Optional[float] = None
    p: Optional[float] = None
    failures: int = 0
    attempts: int = 0
    first_step: int = 0
    last_gain_step: int = 0
    semantic_weight: float = 1.
    progress_weight: float = 1.
    unique_m2: float = 0.
    gain_eq_m2: float = 0.
    reachable: bool = True
    birth_faces: CellSet = frozenset()
    representative: Optional[Key] = None
    semantic_key: Optional[Key] = None
    low_gain: float = 0.
    high_gain: float = 0.
    unique_unknown_m2: float = 0.


@dataclass(frozen=True)
class FloorEstimate:
    mapped_m2: float = 0.
    inspected_m2: float = 0.
    unknown_m2: float = 0.
    continuation_m2: float = 0.
    size_m2: float = 0.
    remaining_m2: float = 0.
    coverage: Optional[float] = None
    size_interval: Interval = (None, None)
    coverage_interval: Interval = (None, None)
    raw_count: int = 0
    reachable_count: int = 0
    admissible_count: int = 0
    group_count: int = 0
    effective_count: float = 0.
    spread_m: float = 0.
    angular_entropy: float = 0.
    sector_gain: Tuple[float, ...] = (0.,) * 8
    Y20: Optional[float] = None
    Y60: Optional[float] = None
    Yall: Optional[float] = None
    fresh_low: Optional[float] = None
    fresh_high: Optional[float] = None
    sample_count: int = 0
    exhausted: bool = False
    stalled: bool = False
    valid: bool = True
    opportunities: Tuple[Opportunity, ...] = ()
    stay_gain_eq_m2: Optional[float] = None
    fresh: Optional[float] = None
    unused_m2: float = 0.
    invalid_reason: Optional[str] = None
    conversion: Tuple[float, ...] = ()
    continuation: Tuple[float, ...] = ()
    new_groups: Tuple[int, ...] = ()
    remaining_interval: Interval = (None, None)


@dataclass(frozen=True)
class StairEvidence:
    step: int
    floor_id: int
    epoch: int
    direction: int
    pose_xyz: XYZ
    yaw: float
    pitch: float
    source: str
    component_cells: CellSet
    centre_xy: XY
    box_index: Optional[int] = None
    box_xyxy: Optional[Tuple[float, ...]] = None
    confidence: Optional[float] = None
    red_pixels: Optional[int] = None
    sam_pixels: Optional[int] = None
    intersection_pixels: Optional[int] = None
    measured_pixels: Optional[int] = None
    rise_m: Optional[float] = None
    risers: Optional[int] = None
    path_xyz: Tuple[XYZ, ...] = ()
    frame_status: str = "answered"
    service_receipt: Optional[str] = None
    overlap: Optional[float] = None
    measured_cells: CellSet = frozenset()


@dataclass
class Portal:
    id: int
    floor_id: int
    direction: int
    anchor_z: float
    centroid_xy: XY
    entry: Optional[XYZ] = None
    inspection_xy: Optional[XY] = None
    axis_yaw: Optional[float] = None
    path: Tuple[XYZ, ...] = ()
    mask_path: Tuple[XYZ, ...] = ()
    state: PortalState = PortalState.HYPOTHESIS
    last_step: int = -1
    first_step: int = 0
    last_semantic_step: int = -1
    last_geometry_step: int = -1
    contradiction_step: int = -1
    observations: int = 0
    independent_hits: int = 0
    attempts: int = 0
    failures: int = 0
    misses: int = 0
    cooldown_until: int = 0
    destination: Optional[int] = None
    edge_id: Optional[int] = None
    support_cells: CellSet = frozenset()
    evidence_keys: List[StairEvidence] = field(default_factory=list)
    confidence: Optional[float] = None
    overlap: Optional[float] = None
    rise_m: float = 0.
    risers: int = 0
    reliability: float = 0.
    selected_by: str = ""
    reason: str = ""
    avoid_floors: Set[int] = field(default_factory=set)
    measured_entry: Optional[XYZ] = None
    rejected_step: Optional[int] = None
    clear_views: List[Tuple[XYZ, float, float]] = field(default_factory=list)
    inspections: int = 0
    previous_flight_actions: int = 0


@dataclass(frozen=True)
class TransitionQuote:
    portal_id: int
    direction: int
    k: int = 0
    from_id: Optional[int] = None
    entry_cell: Optional[Cell] = None
    entry_xy: Optional[XY] = None
    d_floor_m: Optional[float] = None
    leaf_m: Optional[float] = None
    terminal_m: Optional[float] = None
    prefix_actions: int = 0
    approach_actions: Optional[int] = None
    align: int = 0
    validation: int = 0
    flight: int = 0
    exit: int = 0
    orientation: int = 0
    buffer: int = 0
    expected_actions: Optional[int] = None
    upper_actions: Optional[int] = None
    H: Optional[int] = None
    t_preferred: Optional[int] = None
    t_latest: Optional[int] = None
    feasible: bool = False
    veto: Optional[str] = None


@dataclass(frozen=True)
class Option(TransitionQuote):
    gain_prefix: float = 0.
    gain_stay: Optional[float] = None
    gain_destination: Optional[float] = None
    eta: Optional[float] = None
    margin: Optional[float] = None
    delta: Optional[float] = None
    pressure: Optional[float] = None
    kind: str = "new"
    vetoes: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Vote:
    step: int
    floor_id: int
    epoch: int
    portal_id: int
    evidence_revision: int
    pose_xyz: XYZ
    yaw: float
    pitch: float
    entry_cell: Cell
    expires_step: int


@dataclass(frozen=True)
class GateDecision:
    step: int
    floor_id: int
    epoch: int
    trigger: str
    action: str
    disposition: str
    portal_id: Optional[int]
    k: Optional[int]
    ordered_ids: Tuple[int, ...]
    options: Tuple[Option, ...]
    reasons: Tuple[str, ...]
    winning_delta: Optional[float] = None
    evidence_revision: int = 0
    first_vote_step: Optional[int] = None
    vote_count: int = 0
    expires_step: Optional[int] = None


@dataclass
class Transition:
    kind: str
    source_id: int
    source_z: float
    portal_id: Optional[int]
    direction: int
    expected_id: Optional[int]
    start_step: int
    commit_step: Optional[int]
    phase: str
    phase_start: int
    trace_xyz: List[XYZ] = field(default_factory=list)
    progress_step: int = 0
    max_signed_rise: float = 0.
    exit_height: Optional[float] = None
    retreat_index: int = 0
    retreat_step: Optional[int] = None
    outbound_limit: int = 0
    return_reserve: int = 0
    phase_counts: Dict[str, int] = field(default_factory=dict)
    failures: int = 0
    reason: Optional[str] = None
    destination_id: Optional[int] = None
    settled_step: Optional[int] = None


@dataclass
class EpisodeState:
    T: int
    t: int = 0
    charged_through: int = -1
    active_floor: Optional[int] = None
    visit_epoch: int = 0
    confirmed_count: int = 0
    new_switches: int = 0
    returns_used: int = 0
    closed: Set[int] = field(default_factory=set)
    last_new_direction: Optional[int] = None
    phase: str = "PROVISIONAL"
    owner: str = "search"
    selected_portal: Optional[int] = None
    transaction: Optional[Transition] = None
    last_decision_step: int = -1
    pending_vote: Optional[Vote] = None
    next_node_id: int = 0
    next_portal_id: int = 0
    backoffs: Dict[str, int] = field(default_factory=dict)
    samples: List[float] = field(default_factory=list)
    conversions: List[float] = field(default_factory=list)
    continuations: List[float] = field(default_factory=list)
    scores: Dict[int, float] = field(default_factory=dict)
    counters: Dict[str, int] = field(default_factory=dict)


@dataclass
class FloorState:
    floor_id: int
    elevation_m: float
    status: FloorStatus = FloorStatus.PROVISIONAL
    entry_step: int = 0
    search_actions: int = 0
    local_actions: int = 0
    visit_epoch: int = 0
    mapped: CellSet = frozenset()
    inspected: CellSet = frozenset()
    ever_inspected: CellSet = frozenset()
    answered: CellSet = frozenset()
    gain_history: List[float] = field(default_factory=list)
    groups: Tuple[Opportunity, ...] = ()
    attempts: List[dict] = field(default_factory=list)
    yield_samples: List[float] = field(default_factory=list)
    frame_steps: List[int] = field(default_factory=list)
    portal_ids: Set[int] = field(default_factory=set)
    last_review: Optional[GateDecision] = None
    departure_snapshot: Optional[PlanningSnapshot] = None
    orientation_actions: int = 0
    first_target_step: Optional[int] = None
    coverage: Optional[float] = None
