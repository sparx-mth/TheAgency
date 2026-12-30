"""The object memory's later rules: three true answers, the dense second set of viewpoints, sight-blocked rays, the last resort.

Each is a rule of PIGEON's released code that its paper does not describe
(``/fusion_pointcloud_map.py`` lines 770-829, 1055-1155 and 1377-1389).
Objects are built directly, without frames: the rules read an object's
evidence and the floor, nothing else.
"""
from __future__ import annotations

import numpy as np
import pytest

from sparx_agency.core.mapping.objects.pointcloud_fusion.confirmation import apply_response
from sparx_agency.core.mapping.objects.pointcloud_fusion.fusion_map import FusedObjectMap
from sparx_agency.core.mapping.objects.pointcloud_fusion.navigation_goal import walkable_objects
from sparx_agency.core.mapping.objects.pointcloud_fusion.settings import FusionSettings
from sparx_agency.core.mapping.objects.pointcloud_fusion.tracks import FusedObject, LabelTrack
from sparx_agency.core.mapping.objects.pointcloud_fusion.viewpoints import FloorGrid, view_positions
from sparx_agency.core.mapping.objects.pointcloud_fusion.voxels import voxel_keys, voxel_points

SIZE_M, CELL_M = 12.0, 0.1
#: Half a cell off the samples' own 10 cm lattice, so that no sample falls on a cell's edge.
ORIGIN = -SIZE_M / 2 - 0.05
#: Where the test objects stand: clear of the zero coordinate, where truncation makes one voxel two cells wide.
CENTRE = (3.0, 3.0, 0.5)


def cube(center, half=0.2, step=0.05) -> np.ndarray:
    """Voxel keys of a small cube about ``center``: 0.35 m across, so viewpoints lie 1.2 m from its centre."""
    axis = np.arange(-half, half - 1e-9, step) + step / 2
    points = np.array([[center[0] + x, center[1] + y, center[2] + z] for x in axis for y in axis for z in axis])
    return voxel_keys(points, step)


def suspect(memory: FusedObjectMap, confidence: float, center=CENTRE, **state) -> FusedObject:
    track = LabelTrack(volume=1000, confidence=confidence, keys=cube(center))
    obj = FusedObject(labels={memory.target: track}, id=len(memory.objects) + 1, best_label=memory.target,
                      center=np.asarray(center, dtype=np.float64), **state)
    memory.objects.append(obj)
    return obj


def floor(blocked=None) -> FloorGrid:
    cells = int(round(SIZE_M / CELL_M)) + 1
    free = np.ones((cells, cells), dtype=bool)
    return FloorGrid(free, free.copy(), ORIGIN, ORIGIN, CELL_M, sight_blocked=blocked)


def test_three_true_answers_make_a_confirmed_object_reliable_whatever_its_confidence():
    memory = FusedObjectMap("chair")
    obj = suspect(memory, 0.30)
    for step in range(3):
        assert not memory.is_reliable(obj)
        apply_response(obj, "chair", "true", step, memory.settings)
    confidence = obj.labels["chair"].confidence
    assert confidence == pytest.approx(0.30 * 1.2 ** 3) and confidence < memory.settings.reliable_threshold
    assert memory.is_reliable(obj), "0.30 confirmed three times is 0.52: the count is what makes it a goal"
    apply_response(obj, "chair", "unconfirmed", 3, memory.settings)
    assert not memory.is_reliable(obj), "the verifier's LAST answer must be a yes"
    apply_response(obj, "chair", "true", 4, memory.settings)
    assert memory.is_reliable(obj)
    without = FusedObjectMap("chair", FusionSettings(dense_view_sampling=False))
    weak = suspect(without, 0.30, confirmed=True, true_confirmation_count=3)
    assert not without.is_reliable(weak), "the rule belongs to upstream's dense view sampling switch"
    sure = suspect(without, 0.61, confirmed=True)
    assert without.is_reliable(sure) and not without.is_reliable(suspect(without, 0.61)), "confidence alone is not enough"


def test_a_viewing_ray_ends_at_a_sight_blocking_obstacle():
    settings = FusionSettings()
    points = voxel_points(cube(CENTRE), settings.voxel_size_m)
    open_views = view_positions(CENTRE, points, floor(), settings)
    assert len(open_views) == 8 and np.allclose(np.linalg.norm(open_views - CENTRE[:2], axis=1), 1.2)
    blocked = np.zeros_like(floor().explored)
    blocked[:, int((CENTRE[0] + 0.9 - ORIGIN) / CELL_M)] = True       # something tall across, 0.9 m east of it
    views = view_positions(CENTRE, points, floor(blocked), settings)
    along_x = views[np.isclose(views[:, 1], CENTRE[1])]               # the two rays due east and due west
    assert along_x[:, 0].max() == pytest.approx(CENTRE[0] + 0.8), "the last standing sample before the view is blocked"
    assert along_x[:, 0].min() == pytest.approx(CENTRE[0] - 1.2), "the ray the other way is whole"
    assert len(views) == 8 and len(view_positions(CENTRE, points, floor(), settings, rays=32)) == 32


def test_spent_viewpoints_are_drawn_once_more_on_the_dense_ray_set():
    memory = FusedObjectMap("chair")
    memory.floor, memory.image_id = floor(), 7
    obj = suspect(memory, 0.4)
    memory._draw_views(obj)
    memory.suspected = [obj]
    assert len(obj.view_positions) == 8 and len(memory.suspected_views()) == 1
    obj.view_pos_valid[:] = False                                     # every one given up, none visited
    offers = memory.suspected_views()
    assert obj.dense_view_sampling_attempted and len(obj.view_positions) == 32
    # Of the 32, the 8 old directions and their neighbours on either side (0.24 m away) are spent with them.
    assert int(obj.view_pos_valid.sum()) == 8 and len(offers) == 1
    assert bool(obj.view_pos_valid[obj.last_submitted_view_pos]) and obj.image_ids == [7] * 32
    obj.view_pos_valid[:] = False
    assert memory.suspected_views() == [] and len(obj.view_positions) == 32, "the second set is drawn once"
    visited = suspect(memory, 0.4, center=(-3.0, 3.0, 0.5), visited_view_pos_count=3)
    memory._draw_views(visited)
    visited.view_pos_valid[:] = False
    memory.suspected = [visited]
    assert memory.suspected_views() == [] and not visited.dense_view_sampling_attempted, "three visits are enough"
    off = FusedObjectMap("chair", FusionSettings(dense_view_sampling=False))
    off.floor = floor()
    lone = suspect(off, 0.4)
    off._draw_views(lone)
    lone.view_pos_valid[:] = False
    off.suspected = [lone]
    assert off.suspected_views() == [] and len(lone.view_positions) == 8


def test_with_nowhere_left_to_explore_the_best_unreliable_object_is_a_goal():
    memory = FusedObjectMap("chair")
    weak, better = suspect(memory, 0.30, (3.0, 3.0, 0.5)), suspect(memory, 0.55, (6.0, 3.0, 0.5))
    settings = memory.settings
    assert memory.navigation_goal((0.0, 3.0)) is None, "nothing is reliable"
    assert walkable_objects(memory.objects, [], "chair", settings, fallback=True) == [better]
    goal = memory.navigation_goal((0.0, 3.0), fallback=True)
    assert goal == pytest.approx((5.8, 3.0)) and memory.goal.object_id == better.id, "the nearest point of the best one"
    sure, surer = suspect(memory, 0.90, (9.0, 3.0, 0.5)), suspect(memory, 0.95, (-9.0, 3.0, 0.5))
    assert walkable_objects(memory.objects, [], "chair", settings, fallback=True) == [sure, surer]
    surer.blacklisted = True
    assert walkable_objects(memory.objects, [], "chair", settings, fallback=True) == [sure]
    assert walkable_objects([weak], [], "chair", settings, fallback=True) == [], "0.30 is not above 0.5"
    assert walkable_objects(memory.objects, [weak], "chair", settings, fallback=True) == [weak], "a reliable one wins"
    assert walkable_objects(memory.objects, [], "chair", settings) == [], "no fallback unless asked"
