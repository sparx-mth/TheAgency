"""The constants of the PIGEON closing, as the paper and its released code set them.

*PIGEON: VLM-Driven Object Navigation via Points of Interest Selection*
(arXiv 2511.13207, CoRL 2026; ``pechpo/pigeon`` at commit ``4640ab7``, MIT).
Of that method this repository replicates the perception and the terminal
behaviour only -- detector, segmentation, object memory, verification and
STOP -- and none of its exploration: where to search next stays with the
frontier search and RPT*. Paths below are relative to the upstream
``pigeon/`` package.

What the closing itself needs is here; the object memory's constants are
``core/mapping/objects/pointcloud_fusion/settings.FusionSettings``, nested
under ``fusion``. The values ARE the preset: a policy config selects the
method (``{"target_closing": {"method": "pigeon"}}``) and overrides nothing.

Python 3.8 syntax, standard library only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

from sparx_agency.core.common.label_match import normalize_label
from sparx_agency.core.mapping.objects.pointcloud_fusion.settings import FusionSettings

#: The closing implementations ``TargetClosingSettings.method`` may name.
LEGACY, PIGEON = "legacy", "pigeon"
METHODS = (LEGACY, PIGEON, "ascent")

#: Dataset category -> the class PIGEON asks its detectors for (``planner/random_object_planner.py`` lines 136-148).
#: Every other category is asked for under its own name.
PAPER_CLASS_NAMES = {"sofa": "couch", "plant": "potted plant", "tv_monitor": "tv"}


def paper_class_name(category: str) -> str:
    """The detector class PIGEON uses for a dataset category.

    Upstream passes any other category verbatim, underscores included
    (``chest_of_drawers``); here it is normalised (``chest of drawers``),
    because this repository's label tables, detector vocabulary and prompts
    hold normalised strings. Two MP3D categories differ by that underscore.
    """
    return PAPER_CLASS_NAMES.get(category, normalize_label(category))


def _validate(settings, counts=(), lengths=(), switches=()) -> None:
    """Refuse a settings object whose ``counts`` are not positive integers, ``lengths`` not positive finite numbers or ``switches`` not bools."""
    for name in counts:
        value = getattr(settings, name)
        if type(value) is not int or value < 1:
            raise ValueError("%s must be a positive integer, got %r" % (name, value))
    for name in lengths:
        value = getattr(settings, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("%s must be positive and finite, got %r" % (name, value))
    for name in switches:
        if type(getattr(settings, name)) is not bool:
            raise ValueError("%s must be a bool, got %r" % (name, getattr(settings, name)))


@dataclass(frozen=True)
class FinalCheckSettings:
    """The check before a STOP at a reliable object (``planner/vlm_fusion_bev_planner.py`` lines 109-322).

    Attributes:
        enabled: Upstream's ``--final_check`` (on by default, ``run.py`` line 138).
        cooldown_steps: After a check that did not let the STOP through, an
            arrival within this many steps stops unchecked (line 110).
        detector_threshold: Score at which the target is re-detected on a stored frame (line 187).
        min_range_m: A stored frame is used when its camera stood at least this far from the object's centre (line 163).
        max_range_m: ... and at most this far.
        max_points: Object voxels projected into a frame, evenly subsampled (line 145).
        min_points: Fewest of them inside the frame (line 173).
        min_pixels: Fewest distinct pixels they cover, fewest of those inside the re-detected box, and fewest
            of those with a depth reading (lines 176, 203, 210).
        max_depth_fraction: A reading at or beyond this share of the depth range is not compared (line 208).
        depth_tolerance_m: A reading agrees with the object when it is within this of the expected depth (line 214),
        depth_tolerance_ratio: ... or within this share of it, whichever is larger.
        min_agreement: Least share of agreeing readings for a frame to be shown (line 216).
        max_views: Frames shown to the model (line 279).
        outline_px: Width of the outline drawn round the agreeing pixels (line 301).
    """

    enabled: bool = True
    cooldown_steps: int = 10
    detector_threshold: float = 0.15
    min_range_m: float = 1.0
    max_range_m: float = 5.0
    max_points: int = 12000
    min_points: int = 12
    min_pixels: int = 8
    max_depth_fraction: float = 0.99
    depth_tolerance_m: float = 0.12
    depth_tolerance_ratio: float = 0.04
    min_agreement: float = 0.35
    max_views: int = 4
    outline_px: int = 3

    def __post_init__(self) -> None:
        _validate(self, counts=("cooldown_steps", "max_points", "min_points", "min_pixels", "max_views", "outline_px"),
                  lengths=("detector_threshold", "min_range_m", "max_range_m", "max_depth_fraction",
                           "depth_tolerance_m", "depth_tolerance_ratio", "min_agreement"), switches=("enabled",))
        if self.min_range_m > self.max_range_m or max(self.detector_threshold, self.max_depth_fraction,
                                                      self.min_agreement) > 1.0:
            raise ValueError("final_check: min_range_m exceeds max_range_m, or a share exceeds 1")


@dataclass(frozen=True)
class StagnationBanSettings:
    """The stagnation test a vision-language model judges, and the region it bans (same file, lines 92-97 and 848-943).

    Attributes:
        enabled: Run the test.
        after_step: Not before this step of the episode (line 851).
        window: Positions whose mean the agent's position is compared with (lines 854-856).
        radius_m: Within this of that mean the agent is stagnant (line 856),
        viewpoint_radius_m: ... and within this while the goal is a viewpoint not yet faced.
        memory: Positions remembered (line 92).
        min_goal_views: With fewer stored frames that see the goal than this, the goal is banned without asking (line 888).
        max_goal_views: Frames with the goal marked that are shown to the model (line 904).
        recent_views: The latest frames that fill in when fewer see the goal (lines 912-919).
        region_radius_m: A goal within this of a banned one is refused for the rest of the episode (line 96).
        marker_radius_px: Radius of the goal's marker on a frame (``utils/viz.py`` line 550).
    """

    enabled: bool = True
    after_step: int = 40
    window: int = 40
    radius_m: float = 0.6
    viewpoint_radius_m: float = 0.1
    memory: int = 100
    min_goal_views: int = 2
    max_goal_views: int = 4
    recent_views: int = 2
    region_radius_m: float = 3.0
    marker_radius_px: int = 9

    def __post_init__(self) -> None:
        _validate(self, counts=("after_step", "window", "memory", "min_goal_views", "max_goal_views", "recent_views",
                                "marker_radius_px"),
                  lengths=("radius_m", "viewpoint_radius_m", "region_radius_m"), switches=("enabled",))
        if self.memory <= self.window:
            raise ValueError("stagnation_ban.memory must exceed stagnation_ban.window")


@dataclass(frozen=True)
class PigeonClosingSettings:
    """What the PIGEON closing does with a detection, a goal and a stuck agent.

    Attributes:
        score_threshold: A box below this confidence is not fused
            (``planner/random_fusion_planner.py`` line 163, applied on MP3D
            by lines 346-370).
        stop_distance_m: STOP when the goal point is within this, in plan
            view (``planner/random_object_planner.py`` line 57).
        ban_radius_m: A goal within this of a banned point is not taken
            (``planner/random_frontier_planner.py`` line 63).
        stagnation_interval: The stagnation test runs every this many steps
            on one goal (``planner/vlm_object_planner.py`` line 73).
        stagnation_window: ... against the positions held at least this many
            steps ago (line 478).
        stagnation_radius_m: Within this of one of them the goal is given up
            and banned (line 498).
        stagnation_memory: Positions remembered per goal (line 71).
        new_goal_m: A goal that moved farther than this is a new goal for
            the stagnation test (line 399).
        paper_class_names: Ask the detector for PIGEON's own class name
            (:func:`paper_class_name`) instead of this repository's prompts.
        confusers: Ask the language model which classes the target is
            mistaken for and name them in the confirmation prompt
            (``planner/random_fusion_planner.py`` lines 28-73, 112-131).
        candidate_attempts: Tries at a well-formed answer to that question.
            Upstream retries ten times and aborts the episode; here the
            prompt goes without the list after the last try, and says so in
            the record.
        verifier_reply_tokens: Reply budget of a verifier call. Upstream
            sets none; the frontier scorer's own cap (32 tokens) would cut
            the reasoning the prompt asks for.
        final_reach_m: NOT upstream. PIGEON's learned point-goal policy
            walks at the goal until it is within the stop distance; a
            planner on an occupancy grid ends at a standing cell. When no
            standing cell has a route, or the one reached leaves the goal
            beyond the stop distance by no more than this, the closing
            steps straight at the goal over observed free floor.
        max_blocked_steps: NOT upstream. Refused such steps after which the
            goal is banned -- this repository's reading of upstream's rule
            that a goal the point-goal policy gives up on is banned
            (``planner/random_frontier_planner.py`` lines 1589-1591).
        stop_on_last_step: STOP on the episode's last allowed action
            whatever the agent is doing
            (``planner/vlm_fusion_bev_planner.py`` lines 340-365).
        no_frontier_fallback: With no reliable object and nothing left to
            explore, walk to the best unreliable one and STOP there without
            the final check (``planner/vlm_fusion_planner.py`` lines 67-88).
        goal_choice_range_m: A suspect's viewpoint is taken only when the
            search would choose a goal: it holds none, or stands within this
            of the one it holds (``planner/random_frontier_planner.py`` line
            62; ``planner/vlm_fusion_planner.py`` lines 47-66). A reliable
            target pre-empts at once, whatever the search is doing.
        final_check: The check before a STOP at a reliable object.
        stagnation_ban: The stagnation test a model judges, and its region ban.
        fusion: The object memory's constants.
    """

    score_threshold: float = 0.30
    stop_distance_m: float = 0.90
    ban_radius_m: float = 0.5
    stagnation_interval: int = 30
    stagnation_window: int = 50
    stagnation_radius_m: float = 0.2
    stagnation_memory: int = 100
    new_goal_m: float = 0.5
    paper_class_names: bool = True
    confusers: bool = True
    candidate_attempts: int = 3
    verifier_reply_tokens: int = 512
    final_reach_m: float = 0.5
    max_blocked_steps: int = 2
    stop_on_last_step: bool = True
    no_frontier_fallback: bool = True
    goal_choice_range_m: float = 1.0
    final_check: FinalCheckSettings = field(default_factory=FinalCheckSettings)
    stagnation_ban: StagnationBanSettings = field(default_factory=StagnationBanSettings)
    fusion: FusionSettings = field(default_factory=FusionSettings)

    def __post_init__(self) -> None:
        for name, kind in (("fusion", FusionSettings), ("final_check", FinalCheckSettings),
                           ("stagnation_ban", StagnationBanSettings)):
            if isinstance(getattr(self, name), dict):
                object.__setattr__(self, name, kind(**getattr(self, name)))
            if not isinstance(getattr(self, name), kind):
                raise ValueError("%s must be %s or an object of its fields" % (name, kind.__name__))
        for name in ("score_threshold", "stop_distance_m", "ban_radius_m", "stagnation_radius_m", "new_goal_m",
                     "final_reach_m", "goal_choice_range_m"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("%s must be finite and non-negative, got %r" % (name, value))
        if not 0 < self.score_threshold <= 1 or self.stop_distance_m <= 0:
            raise ValueError("score_threshold must lie in (0, 1] and stop_distance_m must be positive")
        for name in ("stagnation_interval", "stagnation_window", "stagnation_memory", "candidate_attempts",
                     "verifier_reply_tokens", "max_blocked_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError("%s must be a positive integer, got %r" % (name, value))
        if self.stagnation_memory <= self.stagnation_window:
            raise ValueError("stagnation_memory must exceed stagnation_window")
        for name in ("paper_class_names", "confusers", "stop_on_last_step", "no_frontier_fallback"):
            if type(getattr(self, name)) is not bool:
                raise ValueError("%s must be a bool" % name)

