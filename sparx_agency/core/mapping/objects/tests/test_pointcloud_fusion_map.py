"""The fused object memory's rules, one frame at a time, on a wall with a patch that is or is not detected.

Pinned against PIGEON's released behaviour (``fusion_pointcloud_map.py``):
what is fused and what is not, how a confidence moves with detections, with
frames that saw the object and did not detect it, and with each verifier
answer; when an object is suspected, when reliable; and the budgets on asking.
"""
from __future__ import annotations

import numpy as np
import pytest

from sparx_agency.core.mapping.objects.pointcloud_fusion.confirmation import apply_response, normalise_response
from sparx_agency.core.mapping.objects.pointcloud_fusion.extraction import FrameCloud
from sparx_agency.core.mapping.objects.pointcloud_fusion.fusion_map import FusedObjectMap
from sparx_agency.core.mapping.objects.pointcloud_fusion.settings import FusionSettings
from sparx_agency.core.mapping.objects.pointcloud_fusion.tracks import FusedObject, LabelTrack, best_label, merge_track
from sparx_agency.core.mapping.objects.pointcloud_fusion.viewpoints import FloorGrid
from sparx_agency.core.mapping.objects.pointcloud_fusion.voxels import voxel_keys

S = FusionSettings()
SHAPE = (120, 160)


def test_empty_frame_fast_path_preserves_seeded_next_observation():
    a, b = [FusedObjectMap("chair", S, np.random.default_rng(42)) for _ in range(2)]
    frame = wall()
    a.observe_empty(0, frame.measured.size)
    b.update(frame, [], image_id=0, yaw=0)
    for memory in (a, b):
        memory.update(frame, [(patch(), 0.8)], image_id=1, yaw=0)
    assert a.diagnostics() == b.diagnostics()
    assert np.array_equal(a.scene, b.scene) and np.array_equal(a.objects[0].keys(), b.objects[0].keys())
    with pytest.raises(ValueError, match="live object"):
        a.observe_empty(2, frame.measured.size)


def wall(depth_m=2.0, camera_x=0.0):
    """A wall at world ``x = depth_m`` seen by a camera at ``(camera_x, 0, 0.88)`` looking along +x."""
    v, u = np.indices(SHAPE, dtype=float)
    scale = 0.01 * (depth_m - camera_x) / 2.0          # the same pixels cover less wall from nearer
    points = np.stack((np.full(SHAPE, depth_m), (SHAPE[1] / 2 - u) * scale, 0.88 + (SHAPE[0] / 2 - v) * scale), axis=-1)
    ok = np.ones(SHAPE, dtype=bool)
    return FrameCloud(points, ok, ok.copy(), np.array([camera_x, 0.0, 0.88]))


def patch(left=50, right=110, top=30, bottom=90):
    mask = np.zeros(SHAPE, dtype=bool)
    mask[top:bottom, left:right] = True
    return mask


class Answers:
    """A verifier that answers from a script and remembers what it was shown."""

    def __init__(self, *script):
        self.script, self.asked = list(script), []

    def __call__(self, image_ids, multiview):
        self.asked.append((tuple(image_ids), multiview))
        return self.script.pop(0) if self.script else None


def memory():
    return FusedObjectMap("chair", S, np.random.default_rng(0))


def test_a_detection_is_fused_only_above_the_suspect_threshold_and_beyond_a_metre():
    m = memory()
    m.update(wall(), [(patch(), 0.25)], image_id=0, yaw=0.0)
    assert not m.objects and m.records[0]["status"] == "below_suspected_threshold"
    m.update(wall(depth_m=0.9), [(patch(), 0.9)], image_id=1, yaw=0.0)
    assert not m.objects and m.records[0]["status"] == "too_close_to_agent"
    m.update(wall(), [(patch(), 0.9)], image_id=2, yaw=0.0)
    assert len(m.objects) == 1 and m.records[0]["status"] == "created" and m.objects[0].id == 1
    assert m.suspected == m.objects and not m.reliable, "seen, not yet confirmed"


def test_overlapping_detections_are_one_object_and_their_confidences_average_by_volume():
    m = memory()
    m.update(wall(), [(patch(), 0.9)], image_id=0, yaw=0.0)
    m.update(wall(), [(patch(left=60, right=120), 0.5)], image_id=1, yaw=0.0)
    assert len(m.objects) == 1 and m.records[0]["status"] == "merged"
    track = m.objects[0].labels["chair"]
    assert track.volume == 2 * 50 * 50 and track.confidence == pytest.approx(0.7)
    m.update(wall(), [(patch(left=0, right=40, top=0, bottom=40), 0.8)], image_id=2, yaw=0.0)
    assert len(m.objects) == 2, "no shared voxels: another object"


def test_an_object_in_view_and_not_detected_loses_confidence_and_one_out_of_view_does_not():
    m = memory()
    m.update(wall(), [(patch(), 0.9)], image_id=0, yaw=0.0)
    m.update(wall(), [], image_id=1, yaw=0.0)
    track = m.objects[0].labels["chair"]
    seen = track.confidence
    assert 0.8 < seen < 0.9 and track.volume > 2500, "a zero, weighted by the voxels the frame's scene cloud shares"
    elsewhere = wall()
    away = FrameCloud(elsewhere.points + (0, 5.0, 0), elsewhere.measured, elsewhere.in_range, elsewhere.position)
    m.update(away, [], image_id=2, yaw=0.0)
    assert track.confidence == seen


def test_each_answer_moves_the_confidence_as_upstream_does():
    def fresh(confidence=0.5):
        return FusedObject(labels={"chair": LabelTrack(volume=100, confidence=confidence,
                                                       keys=voxel_keys(np.ones((5, 3)), 0.05))}, id=1, best_label="chair")
    obj = fresh()
    assert apply_response(obj, "chair", "True", 4, S)["response"] == "true"
    assert obj.confirmed and obj.labels["chair"].confidence == pytest.approx(0.6) and obj.true_confirmation_count == 1
    apply_response(obj, "chair", "false", 7, S)
    assert not obj.confirmed and obj.labels["chair"].confidence == pytest.approx(0.42) and obj.last_confirm_step == 7
    apply_response(obj, "chair", "unconfirmed", 8, S)
    assert not obj.confirmed and obj.labels["chair"].confidence == pytest.approx(0.42) and obj.confirmation_count == 3
    capped = fresh(0.95)
    apply_response(capped, "chair", "true", 1, S)
    assert capped.labels["chair"].confidence == 1.0
    outside = fresh()
    apply_response(outside, "chair", "outdoor", 1, S)
    assert outside.blacklisted and outside.labels["chair"].confidence == pytest.approx(-0.5)
    junk = fresh()
    assert apply_response(junk, "chair", "maybe?", 1, S)["response"] == "unconfirmed" and junk.confirmation_count == 1
    assert normalise_response(None) == "unconfirmed" and normalise_response(" TRUE ") == "true"
    assert apply_response(fresh(), "sofa", "true", 1, S) is None, "no cloud for that label: nothing applied"


def test_a_confirmed_confident_object_is_reliable_and_a_refused_one_stays_suspected():
    yes = Answers("true")
    m = memory()
    m.update(wall(), [(patch(), 0.9)], image_id=0, yaw=0.0, confirm=yes)
    assert yes.asked == [((0,), False)] and m.reliable == m.objects and not m.suspected and m.has_object()
    assert m.confirmations[0]["context"] == "single_view"
    no = Answers("false")
    m = memory()
    m.update(wall(), [(patch(), 0.9)], image_id=0, yaw=0.0, confirm=no)
    assert not m.reliable and m.suspected == m.objects and m.objects[0].labels["chair"].confidence == pytest.approx(0.63)
    weak = Answers("true")
    m = memory()
    m.update(wall(), [(patch(), 0.4)], image_id=0, yaw=0.0, confirm=weak)
    assert not m.reliable, "confirmed, but 0.48 is under the reliable threshold"
    m.update(wall(), [(patch(), 0.4)], image_id=1, yaw=0.0, confirm=weak)
    m.update(wall(), [(patch(), 0.4)], image_id=2, yaw=0.0, confirm=weak)
    assert len(weak.asked) == 1, "a confirmed object in sight is not asked about again"


def test_the_verifier_is_asked_at_most_once_a_frame_every_third_step_and_five_times_an_object():
    script = Answers(*["unconfirmed"] * 20)
    m = memory()
    for step in range(20):
        m.update(wall(), [(patch(), 0.9)], image_id=step, yaw=0.0, confirm=script)
    assert [ids[0] for ids, _ in script.asked] == [0, 3, 6, 9, 12], "steps 1, 4, 7, 10, 13 of the memory"
    assert m.objects[0].confirmation_count == 5
    two = Answers("false", "true")
    m = memory()
    m.update(wall(), [(patch(), 0.9), (patch(left=0, right=40, top=0, bottom=40), 0.9)], image_id=0, yaw=0.0, confirm=two)
    assert len(two.asked) == 1 and [o.confirmation_count for o in m.objects] == [1, 1], "one call, applied to both"


def test_a_label_wins_by_volume_times_confidence_and_a_merge_without_volume_changes_nothing():
    obj = FusedObject(labels={"chair": LabelTrack(100, 0.5, voxel_keys(np.ones((3, 3)), 0.05)),
                              "stool": LabelTrack(300, 0.2, voxel_keys(np.ones((3, 3)), 0.05)),
                              "bench": LabelTrack()}, id=1, best_label="chair")
    assert best_label(obj) == "stool"
    obj.labels["stool"].confidence = -0.2
    assert best_label(obj) == "chair"
    empty = LabelTrack()
    merge_track(LabelTrack(), empty)
    assert empty.volume == 0 and empty.confidence == 0.0


def explored_floor(size=8.0, resolution=0.1):
    n = int(size / resolution)
    xs = -size / 2 + (np.arange(n) + 0.5) * resolution
    free = np.tile(xs < 1.8, (n, 1))                      # everything in front of the wall, to the body's clearance
    return FloorGrid(free, free.copy(), -size / 2, -size / 2, resolution)


def test_a_suspect_is_looked_at_from_a_viewpoint_and_the_views_are_shown_together():
    script = Answers("false", "true")
    m = memory()
    m.update(wall(), [(patch(), 0.9)], image_id=0, yaw=0.0, floor=explored_floor(), confirm=script)
    assert len(m.objects[0].view_positions) == 3 and m.objects[0].image_ids == [0, 0, 0]
    views = m.suspected_views()
    assert len(views) == 1 and views[0][0] is m.objects[0]
    obj, view = views[0]
    assert m.suspected_views()[0][1].tolist() == view.tolist(), "the viewpoint in force is kept"
    yaw = float(np.arctan2(obj.center[1] - view[1], obj.center[0] - view[0]))
    near = wall(camera_x=float(view[0]))
    there = FrameCloud(near.points, near.measured, near.in_range, np.array([view[0], view[1], 0.88]))
    m.update(there, [], image_id=7, yaw=yaw, floor=explored_floor(), confirm=script)
    shown, multiview = script.asked[-1]
    assert multiview and set(shown) == {0, 7}, "the frame it was first seen in and the frame from the viewpoint"
    assert sorted(obj.image_ids) == [0, 0, 7], "the visited viewpoint's slot now holds the frame taken there"
    assert obj.directional_confirmation_count == 1 and obj.visited_view_pos_count == 1 and obj.confirmed
    assert m.confirmations[-1]["context"] == "multiview"
    assert all(not np.allclose(v, view) for _, v in m.suspected_views()), "a visited viewpoint is not offered again"


def test_budgets_floors_and_removal():
    script = Answers("false")
    m = memory()
    m.update(wall(), [(patch(), 0.9)], image_id=0, yaw=0.0, floor=explored_floor(), floor_id=3, confirm=script)
    obj = m.objects[0]
    assert m.suspected_views(floor_id=3) and not m.suspected_views(floor_id=4), "another storey's object is not walked to"
    obj.directional_confirmation_count = S.max_active_confirmations
    assert not m.suspected_views(), "three looks from viewpoints are the budget"
    obj.directional_confirmation_count, obj.confirmation_count = 0, S.max_confirmations
    assert not m.suspected_views()
    assert m.referenced_images() == {0}
    assert m.remove_object(obj.id) and not m.objects and not m.suspected and not m.remove_object(obj.id)
    assert m.navigation_goal((0.0, 0.0)) is None
