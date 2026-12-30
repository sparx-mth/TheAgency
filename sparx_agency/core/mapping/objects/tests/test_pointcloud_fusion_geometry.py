"""The geometry under the fused object memory: voxels, clustering, mask extraction, viewpoints, the goal point.

Each rule is pinned against the definition it replicates -- scikit-learn's
DBSCAN and OpenCV's erosion where those are installed -- or against a
hand-built scene whose answer is known.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from sparx_agency.core.mapping.objects.pointcloud_fusion.clustering import eps_components, largest_dbscan_cluster
from sparx_agency.core.mapping.objects.pointcloud_fusion.extraction import (
    FrameCloud, depth_supported, detection_track, erode, scene_keys)
from sparx_agency.core.mapping.objects.pointcloud_fusion.navigation_goal import GoalSelector, navigation_points
from sparx_agency.core.mapping.objects.pointcloud_fusion.settings import FusionSettings
from sparx_agency.core.mapping.objects.pointcloud_fusion.tracks import FusedObject, LabelTrack
from sparx_agency.core.mapping.objects.pointcloud_fusion.viewpoints import (
    FloorGrid, assign_view_positions, mark_view_visited, view_positions)
from sparx_agency.core.mapping.objects.pointcloud_fusion.voxels import (
    merged, random_subset, shared_voxels, voxel_keys, voxel_points)

S = FusionSettings()


def test_voxel_keys_truncate_toward_zero_and_round_trip():
    points = np.array([[0.049, 0.0, 0.0], [0.051, 0.0, 0.0], [-0.049, 0.0, 0.0], [1.234, -2.345, 0.777]])
    keys = voxel_keys(points, 0.05)
    assert len(keys) == 3, "+0.049 and -0.049 share the voxel that straddles zero, as upstream's astype(int) makes them"
    corners = voxel_points(keys, 0.05)
    assert {tuple(np.round(c, 6)) for c in corners} == {(0.0, 0.0, 0.0), (0.05, 0.0, 0.0), (1.2, -2.3, 0.75)}
    assert np.array_equal(voxel_keys(corners + 1e-9 * np.sign(corners), 0.05), keys)
    assert shared_voxels(keys, keys[:2]) == 2 and shared_voxels(keys, voxel_keys(np.zeros((0, 3)), 0.05)) == 0
    assert np.array_equal(merged(keys[:1], keys[1:]), keys)
    with pytest.raises(ValueError, match="index range"):
        voxel_keys(np.array([[1e9, 0.0, 0.0]]), 0.05)


def test_random_subset_is_bounded_and_reproducible():
    points = np.arange(300, dtype=float).reshape(100, 3)
    a = random_subset(points, 10, np.random.default_rng(3))
    b = random_subset(points, 10, np.random.default_rng(3))
    assert a.shape == (10, 3) and np.array_equal(a, b) and random_subset(points, 500, np.random.default_rng(3)) is points


def test_the_largest_cluster_is_scikit_learns_on_random_scenes():
    cluster = pytest.importorskip("sklearn.cluster")
    rng = np.random.default_rng(7)
    for trial in range(8):
        n = int(rng.integers(400, 4000))
        blobs = [rng.normal(centre, spread, size=(n // 3, 3)) for centre, spread in
                 (((0, 0, 0), 0.15), ((0.9 + 0.2 * trial, 0, 0), 0.1), ((0, 2.5, 0.3), 0.25))]
        points = np.concatenate(blobs + [rng.uniform(-2, 4, size=(80, 3))])
        reference = cluster.DBSCAN(eps=0.2, min_samples=100).fit(points)
        labels = reference.labels_
        expected = points[labels == np.bincount(labels[labels >= 0]).argmax()] if (labels >= 0).any() else points[:0]
        mine = largest_dbscan_cluster(points, 0.2, 100)
        assert mine.shape == expected.shape and np.array_equal(np.sort(mine, axis=0), np.sort(expected, axis=0))


def test_clusters_join_across_a_gap_of_empty_cells_and_split_just_beyond_eps():
    """Two sheets 0.19 m apart are one component; 0.21 m apart, two -- though cells lie empty between them either way."""
    ys, zs = np.meshgrid(np.arange(0, 0.5, 0.02), np.arange(0, 0.5, 0.02))
    sheet = np.stack((np.zeros(ys.size), ys.ravel(), zs.ravel()), axis=1)
    for gap, components in ((0.19, 1), (0.21, 2)):
        points = np.concatenate((sheet, sheet + (gap, 0, 0)))
        assert len(np.unique(eps_components(points, 0.2))) == components
        expected = len(points) if components == 1 else len(sheet)
        assert len(largest_dbscan_cluster(points, 0.2, 100)) == expected
    assert largest_dbscan_cluster(sheet[:50], 0.2, 100).shape == (0, 3), "fewer points than min_samples: no cluster"


def test_erosion_is_opencvs_and_the_frame_border_does_not_erode():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(1)
    mask = np.zeros((60, 80), dtype=np.uint8)
    mask[:30, :40] = 1                       # touches the top and left borders
    mask[35:55, 50:75] = 1
    mask[rng.integers(0, 60, 40), rng.integers(0, 80, 40)] ^= 1
    for iterations in (1, 3, 5):
        assert np.array_equal(erode(mask, iterations), cv2.erode(mask, None, iterations=iterations) > 0)
    assert np.array_equal(erode(mask, 0), mask > 0)


def wall_frame(depth_m=2.0, shape=(120, 160), far_columns=0):
    """A wall ``depth_m`` ahead of a camera at the origin looking along +x; the last ``far_columns`` beyond the range."""
    v, u = np.indices(shape, dtype=float)
    points = np.stack((np.full(shape, depth_m), (shape[1] / 2 - u) * 0.01, 0.88 + (shape[0] / 2 - v) * 0.01), axis=-1)
    measured = np.ones(shape, dtype=bool)
    in_range = measured.copy()
    if far_columns:
        in_range[:, -far_columns:] = False
    return FrameCloud(points, measured, in_range, np.array([0.0, 0.0, 0.88]))


def test_a_mask_is_eroded_cut_to_the_trusted_range_and_refused_when_too_little_is_left():
    frame = wall_frame(far_columns=80)
    mask = np.zeros((120, 160), dtype=bool)
    mask[40:80, 60:100] = True               # the right half of it lies beyond the range
    kept = depth_supported(erode(mask, S.erosion_iterations), frame.in_range, S)
    assert kept is not None and kept.sum() == 30 * 15
    mostly_far = np.zeros_like(mask)
    mostly_far[40:80, 72:140] = True
    assert depth_supported(erode(mostly_far, S.erosion_iterations), frame.in_range, S) is None, "under a quarter in range"
    small = np.zeros_like(mask)
    small[40:55, 60:75] = True
    assert depth_supported(erode(small, S.erosion_iterations), frame.in_range, S) is None, "under 100 pixels after erosion"


def test_a_detection_becomes_its_largest_cluster_and_the_scene_cloud_skips_unmeasured_pixels():
    frame = wall_frame()
    mask = np.zeros((120, 160), dtype=bool)
    mask[30:90, 50:110] = True
    rng = np.random.default_rng(0)
    track, record = detection_track(frame, mask, 0.8, S, rng)
    assert record["status"] == "projected" and track.volume == 50 * 50 and track.confidence == 0.8
    assert 60 <= len(track.keys) <= 140 and np.allclose(voxel_points(track.keys, 0.05)[:, 0], 2.0)
    none, record = detection_track(frame, np.zeros_like(mask), 0.8, S, rng)
    assert none is None and record["status"] == "too_few_in_range_pixels"
    sparse = np.zeros_like(mask)
    sparse[::3, ::3] = True                  # 2,160 pixels, none with 100 neighbours within eps after erosion removes them
    assert detection_track(frame, sparse, 0.8, S, rng)[0] is None
    with pytest.raises(ValueError, match="mask shape"):
        detection_track(frame, np.zeros((10, 10), bool), 0.8, S, rng)
    half = FrameCloud(frame.points, np.indices((120, 160))[1] < 80, frame.in_range, frame.position)
    assert voxel_points(scene_keys(half, S, rng), 0.05)[:, 1].min() >= -0.01, "only the measured half is sampled"


def floor(free_x=(-3.0, 1.7), size=8.0, resolution=0.1):
    """Explored, steppable floor for ``free_x[0] <= x < free_x[1]``; everything else unexplored."""
    n = int(size / resolution)
    xs = -size / 2 + (np.arange(n) + 0.5) * resolution
    explored = np.tile((xs >= free_x[0]) & (xs < free_x[1]), (n, 1))
    return FloorGrid(explored, explored.copy(), -size / 2, -size / 2, resolution)


def test_viewpoints_are_the_farthest_steppable_sample_of_each_ray_that_has_explored_floor():
    cloud = np.array([[2.0, -0.25, 0.4], [2.0, 0.25, 0.9]])            # 0.71 m across: viewing distance 1.41 m
    views = view_positions((2.0, 0.0, 0.65), cloud, floor(), S)
    assert views is not None and len(views) == 3, "the three rays that leave the wall toward explored floor"
    assert np.all(views[:, 0] < 1.5) and np.allclose(np.hypot(views[:, 0] - 2.0, views[:, 1]), 1.4, atol=1e-6)
    blocked = view_positions((2.0, 0.0, 0.65), cloud, floor(free_x=(-3.0, 1.5)), S)
    assert blocked.shape == (0, 2), "a ray whose first sample is unexplored ends there, as upstream's does"
    assert view_positions((2.0, 0.0, 0.65), cloud, floor(free_x=(-3.0, -2.5)), S).shape == (0, 2)
    huge = np.array([[0.0, -3.0, 0.0], [0.0, 3.0, 2.0]])               # wider than the 3 m viewing distance
    capped = view_positions((0.0, 0.0, 1.0), huge, floor(), S)
    assert len(capped) == 5 and np.allclose(np.hypot(capped[:, 0], capped[:, 1]), S.view_max_radius_m), \
        "the rays start and end at the viewing limit: one sample each, on the explored side"


def test_redrawn_viewpoints_inherit_what_was_known_and_a_visit_needs_arrival_and_alignment():
    obj = FusedObject(labels={"chair": LabelTrack()}, id=1, best_label="chair", center=np.array([2.0, 0.0, 0.6]))
    assign_view_positions(obj, np.array([[1.0, 0.0], [1.3, 0.7], [1.3, -0.7]]), 5, S)
    assert obj.image_ids == [5, 5, 5] and obj.view_pos_valid.all() and not obj.need_more_view_pos
    obj.view_pos_valid[1] = False
    obj.last_submitted_view_pos = 0
    assign_view_positions(obj, np.array([[1.05, 0.0], [1.3, 0.72]]), 9, S)
    assert list(obj.view_pos_valid) == [True, False] and obj.last_submitted_view_pos == 0 and obj.need_more_view_pos
    grid = floor()
    assert not mark_view_visited(obj, (0.2, 0.0), 0.0, grid, 11, S), "0.85 m from the viewpoint"
    assert not mark_view_visited(obj, (1.0, 0.0), math.radians(40), grid, 11, S), "there, but looking away"
    assert mark_view_visited(obj, (1.0, 0.1), math.radians(-10), grid, 11, S)
    assert obj.visited_view_pos_count == 1 and not obj.view_pos_valid[0] and obj.image_ids[0] == 11
    assert not mark_view_visited(obj, (1.0, 0.1), 0.0, grid, 12, S), "a viewpoint is visited once"


def obj_with(points, confidence=0.9, object_id=1):
    return FusedObject(labels={"chair": LabelTrack(volume=len(points), confidence=confidence,
                                                   keys=voxel_keys(points, 0.05))}, id=object_id, best_label="chair")


def test_the_goal_leaves_out_the_floor_strip_under_an_object_and_keeps_a_hanging_one_whole():
    ys, zs = np.meshgrid(np.arange(-0.3, 0.3, 0.05), np.arange(0.0, 0.8, 0.05))
    chair = np.stack((np.full(ys.size, 2.0), ys.ravel(), zs.ravel()), axis=1) + 0.01
    gx, gy = np.meshgrid(np.arange(1.0, 3.0, 0.05), np.arange(-1.0, 1.0, 0.05))
    ground = np.stack((gx.ravel(), gy.ravel(), np.zeros(gx.size)), axis=1) + 0.01
    points, ids = navigation_points([obj_with(chair)], "chair", ground, S)
    assert points[:, 2].min() > 0.08 and len(points) < len(voxel_keys(chair, 0.05)) and set(ids) == {1}
    picture = chair + (0, 0, 1.2)
    assert len(navigation_points([obj_with(picture)], "chair", ground, S)[0]) == len(voxel_keys(picture, 0.05))
    assert len(navigation_points([obj_with(chair)], "chair", None, S)[0]) < len(voxel_keys(chair, 0.05)), \
        "no floor in view: the object's own lower edge stands in for it"
    assert navigation_points([], "chair", ground, S)[0].shape == (0, 3)


def test_the_goal_point_holds_still_until_it_moved_enough():
    goal = GoalSelector(S)
    ids = np.array([4, 4])
    first = goal.select(np.array([[2.0, 0.0, 0.5], [2.0, 1.0, 0.5]]), ids, (0.0, 0.0))
    assert np.allclose(first, (2.0, 0.0)) and goal.object_id == 4
    assert goal.select(np.array([[2.05, 0.0, 0.5]]), ids[:1], (0.0, 0.0)) is first, "moved 5 cm"
    assert goal.select(np.array([[2.0, 0.4, 0.5]]), ids[:1], (-1.0, 0.0)) is first, "moved 40 cm, agent 3 m away"
    assert np.allclose(goal.select(np.array([[2.0, 0.4, 0.5]]), ids[:1], (0.8, 0.0)), (2.0, 0.4)), "... and 1.3 m away"
    assert goal.select(np.zeros((0, 3)), ids[:0], (0.0, 0.0)) is None and goal.object_id is None
