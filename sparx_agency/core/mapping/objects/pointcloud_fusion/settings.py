"""The constants of the fused object memory, each as PIGEON's released code sets it.

Sources are files of ``pechpo/pigeon`` at commit ``4640ab7``; ``FPM`` is
``pigeon/mapping/fusion_pointcloud_map.py``, ``OPM`` is
``pigeon/mapping/object_pointcloud_map.py``, ``GEO`` is
``pigeon/utils/geometry_utils_gpu.py`` and ``WRK`` is ``pigeon/eval/worker.py``.
Table 10 of the paper (arXiv 2511.13207) names four of them: the suspect
threshold 0.25, the target threshold 0.70, at most 5 confirmations of an
object and at most 3 of them active.

Python 3.8 syntax, standard library only.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class FusionSettings:
    """Every number the memory uses. Distances in metres, angles in radians.

    Attributes:
        reliable_threshold: Confidence above which a confirmed object is a
            target to walk to. 0.6: the value ``WRK`` line 1095 applies on
            MP3D and HM3D-OVON; the constructor default (``FPM`` line 149,
            the paper's 0.70) is what HM3D v1 and v2 run with.
        suspected_threshold: Confidence above which a detection is fused and
            an object is worth confirming (``FPM`` line 150).
        erosion_iterations: 3x3 erosions of a mask before it is projected
            (``erosion_size=5``, ``random_fusion_planner.py`` line 78).
        min_in_range_pixels: Fewest mask pixels, before and after the pixels
            beyond the depth range are removed (``OPM`` line 26).
        min_in_range_ratio: Least share of the eroded mask inside the depth
            range (``OPM`` line 25).
        out_of_range_fraction: A reading beyond this share of the sensor's
            range is out of range (``obstacle_map.py`` line 485).
        max_detection_points: Points kept of one detection's cluster
            (``FPM`` line 152).
        pre_cluster_factor: The cloud is cut to this many times
            ``max_detection_points`` before clustering (``FPM`` line 939).
        scene_cloud_points: Pixels sampled from a frame for the overlap
            tests (``FPM`` line 154).
        voxel_size_m: Edge of the voxels a cloud is stored as (``FPM`` line 159).
        dbscan_eps_m: DBSCAN neighbourhood radius (``GEO`` line 74).
        dbscan_min_samples: DBSCAN core threshold (``GEO`` line 74).
        min_intersection_voxels: Shared voxels above which a detection is an
            existing object, and an object is in view (``FPM`` line 175).
        min_detection_range_m: A detection whose nearest point is no farther
            than this, in plan view, is not fused (``FPM`` line 992).
        confirm_boost: Confidence factor of a "true" answer, capped at 1
            (``FPM`` line 1214).
        confirm_decay: Confidence factor of a "false" answer (``FPM`` line 1216).
        max_confirmations: Verifier calls one object may receive (``FPM``
            lines 1308 and 1357; the paper's t_con).
        max_active_confirmations: Of those, the ones made from a viewpoint
            walked to (``FPM`` line 778; the paper's t_acon).
        confirm_gap_steps: Updates between two confirmations of one object
            (``FPM`` line 1309).
        view_rays: Directions tried around an object (``FPM`` line 1070).
        view_step_m: Sampling step along a ray (``FPM`` line 1088).
        view_min_radius_m: Shortest viewing distance (``FPM`` line 1067).
        view_max_radius_m: Longest viewing distance (``FPM`` line 1067).
        view_diameter_gain: Viewing distance per metre of object diameter
            (``FPM`` line 1067).
        view_start_min_m: A ray starts at least this far from the centre
            (``FPM`` line 1089).
        view_start_margin_m: ... or this far beyond the object's radius.
        view_arrival_m: Within this of a viewpoint the agent is at it
            (``FPM`` line 1351).
        view_alignment_rad: ... and within this of facing the object it has
            looked from it (``FPM`` line 1351, 15 degrees).
        max_view_visits: Viewpoints of one object visited before the rest
            are given up (``FPM`` line 1353).
        min_view_positions: Fewer viewpoints than this and they are drawn
            again when the object is next detected (``FPM`` line 1153).
        view_match_m: A redrawn viewpoint this near an old one inherits its
            state (``FPM`` line 1137).
        view_resubmit_m: ... and the walk in progress when within this
            (``FPM`` line 1149).
        view_inaccessible_m: A viewpoint within this of a goal given up is
            marked unreachable (``FPM`` line 1362).
        floor_radius_m: Scene points within this of an object, in plan view,
            estimate the floor beside it (``FPM`` line 612).
        floor_min_points: Fewest such points for an estimate (``FPM`` line 614).
        floor_percentile: The height percentile taken as the floor (``FPM`` line 615).
        floor_gap_above_m: An object whose lowest point stands farther above
            the floor than this is not filtered (``FPM`` line 629).
        floor_gap_below_m: ... nor one that reaches this far below it.
        floor_clearance_m: Points no higher than this above the floor are
            not walked to (``FPM`` line 635).
        floor_min_retained: Fewest points the filter may leave (``FPM`` line 643).
        floor_max_retained: The most it ever requires.
        floor_retained_fraction: The share of the cloud it requires in between.
        goal_keep_m: A goal that moved less than this is kept (``FPM`` line 557).
        goal_keep_far_m: ... and one that moved less than this while the
            agent is beyond ``goal_far_range_m``.
        goal_far_range_m: See ``goal_keep_far_m``.
        dense_view_sampling: Upstream's ``--dense_view_sampling`` (on by
            default, ``run.py`` line 132). It turns on two rules: an object
            whose viewpoints ran out before three were visited has them
            drawn once more on ``dense_view_rays`` (``FPM`` lines 781-789),
            and ``reliable_true_confirmations`` "true" answers make a
            confirmed object reliable whatever its confidence (``FPM`` lines
            1382-1384).
        dense_view_rays: Directions of that second draw (``FPM`` line 1070).
        dense_invalid_radius_m: A densely drawn viewpoint this near one
            already given up is given up too (``FPM`` line 1146).
        reliable_true_confirmations: See ``dense_view_sampling``.
        fallback_confidence: With no reliable object and nowhere left to
            explore, an object at or above this is walked to (``FPM`` lines
            806 and 821).
        fallback_best_confidence: ... and failing any, the single most
            confident one when it is above this (``FPM`` line 826; 0.5 is
            the multi-floor value, which is how upstream runs MP3D).
    """

    reliable_threshold: float = 0.6
    suspected_threshold: float = 0.25
    erosion_iterations: int = 5
    min_in_range_pixels: int = 100
    min_in_range_ratio: float = 0.25
    out_of_range_fraction: float = 0.95
    max_detection_points: int = 3000
    pre_cluster_factor: int = 2
    scene_cloud_points: int = 10000
    voxel_size_m: float = 0.05
    dbscan_eps_m: float = 0.2
    dbscan_min_samples: int = 100
    min_intersection_voxels: int = 20
    min_detection_range_m: float = 1.0
    confirm_boost: float = 1.2
    confirm_decay: float = 0.7
    max_confirmations: int = 5
    max_active_confirmations: int = 3
    confirm_gap_steps: int = 3
    view_rays: int = 8
    view_step_m: float = 0.1
    view_min_radius_m: float = 1.0
    view_max_radius_m: float = 3.0
    view_diameter_gain: float = 2.0
    view_start_min_m: float = 0.2
    view_start_margin_m: float = 0.05
    view_arrival_m: float = 0.6
    view_alignment_rad: float = math.pi / 12.0
    max_view_visits: int = 3
    min_view_positions: int = 3
    view_match_m: float = 0.1
    view_resubmit_m: float = 0.5
    view_inaccessible_m: float = 0.5
    floor_radius_m: float = 1.0
    floor_min_points: int = 20
    floor_percentile: float = 10.0
    floor_gap_above_m: float = 0.35
    floor_gap_below_m: float = 0.15
    floor_clearance_m: float = 0.08
    floor_min_retained: int = 3
    floor_max_retained: int = 20
    floor_retained_fraction: float = 0.10
    goal_keep_m: float = 0.1
    goal_keep_far_m: float = 0.5
    goal_far_range_m: float = 2.0
    dense_view_sampling: bool = True
    dense_view_rays: int = 32
    dense_invalid_radius_m: float = 0.3
    reliable_true_confirmations: int = 3
    fallback_confidence: float = 0.9
    fallback_best_confidence: float = 0.5

    def __post_init__(self) -> None:
        counts = ("erosion_iterations", "min_in_range_pixels", "max_detection_points", "pre_cluster_factor",
                  "scene_cloud_points", "dbscan_min_samples", "min_intersection_voxels", "max_confirmations",
                  "max_active_confirmations", "confirm_gap_steps", "view_rays", "max_view_visits",
                  "min_view_positions", "floor_min_points", "floor_min_retained", "floor_max_retained",
                  "dense_view_rays", "reliable_true_confirmations")
        switches = ("dense_view_sampling",)
        for name in counts:
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "erosion_iterations" else 1):
                raise ValueError("%s must be a positive integer, got %r" % (name, value))
        for name in switches:
            if type(getattr(self, name)) is not bool:
                raise ValueError("%s must be a bool, got %r" % (name, getattr(self, name)))
        for name in self.__dataclass_fields__:
            if name in counts or name in switches:
                continue
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("%s must be positive and finite, got %r" % (name, value))
        if not self.suspected_threshold < self.reliable_threshold <= 1.0:
            raise ValueError("thresholds must satisfy suspected < reliable <= 1")
        if self.min_in_range_ratio > 1.0 or self.out_of_range_fraction > 1.0 or self.floor_retained_fraction > 1.0:
            raise ValueError("a ratio or fraction cannot exceed 1")
        if not self.fallback_best_confidence <= self.fallback_confidence <= 1.0:
            raise ValueError("fallback thresholds must satisfy fallback_best_confidence <= fallback_confidence <= 1")
        if self.confirm_boost < 1.0 or self.confirm_decay > 1.0:
            raise ValueError("confirm_boost must be at least 1 and confirm_decay at most 1")
        if self.view_min_radius_m > self.view_max_radius_m or self.floor_min_retained > self.floor_max_retained:
            raise ValueError("a minimum exceeds its maximum")
        if self.max_active_confirmations > self.max_confirmations:
            raise ValueError("max_active_confirmations cannot exceed max_confirmations")
