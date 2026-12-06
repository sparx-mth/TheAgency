"""The ground-truth on-object filter inside the VLM frontier policy (``--agent rpt``), as the factory builds it.

The filter (``ground_truth/perception.py``, on at 0.25 m since 2026-11-10) was written for the room-LLM
pipeline: on MP3D's Z6MFQCViBuw the semantic sensor painted goal chairs across a staircase wall 3-7 m from
where they stand. The VLM pipeline reaches it through three links -- the factory's oracle branch, the
episode-scoped detector it builds for ``rpt`` and the policy's own perception cycle (``TargetStairCycle``) --
and the filter's own tests exercise none of them together.

Without habitat-sim: one frame of each benchmark's camera, the agent at the origin looking along +x with its
camera level, holds three goal chairs painted on a wall 2 m ahead. A pixel's world ``x`` is then its depth, so
each annotated box is placed along ``x`` alone and is wide in ``y`` and ``z``: the real chair's box is on the
wall, the phantom's 5 m behind it, and the leaking chair's box is on the wall while its upper rows read 4 m --
the room behind the wall, inside the depth range. The frame goes through the policy's own perception step, with
the filter at its default and switched off.
"""
from __future__ import annotations

import numpy as np
import pytest

from sparx_agency.core.planning.object_search.perception.cycle import TargetStairCycle
from sparx_agency.core.planning.object_search.policy import RPTSearchPolicy
from sparx_agency.core.planning.objnav.labels.datasets.hm3d import hm3d_label_mapper
from sparx_agency.core.planning.objnav.labels.datasets.mp3d import mp3d_label_mapper
from sparx_agency.core.planning.objnav.types.episode import ObjNavEpisode
from sparx_agency.core.planning.objnav.types.observation import ObjNavObservation
from sparx_agency.core.planning.objnav.types.pose import AgentPose
from sparx_agency.tasks.planning.objnav_benchmark_runtime.ground_truth.hm3d_categories import HM3D_TABLE
from sparx_agency.tasks.planning.objnav_benchmark_runtime.ground_truth.mp3d_categories import MP3D_TABLE, MP3DAnnotation
from sparx_agency.tasks.planning.objnav_benchmark_runtime.ground_truth.perception import (
    DEFAULT_ON_OBJECT_M, GroundTruthDetector, GroundTruthSegmenter)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.ground_truth.source import GroundTruthSource
from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.entrypoint import method_defaults
from sparx_agency.tasks.planning.objnav_benchmark_runtime.hm3d.protocol import HM3D_V1
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import MP3D_V1
from sparx_agency.tasks.planning.objnav_benchmark_runtime.policy_factory import build_policy, detector_vocabulary
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_ground_truth_perception import arguments
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_method import FakeLLM

#: ``benchmark -> (label mapper, category table, protocol, how its environment names an annotated instance)``: the
#: source each adapter's ``run.py`` builds and what its environment's ``_annotations()`` hands it.
BENCHMARKS = {
    "hm3d": (hm3d_label_mapper, HM3D_TABLE, HM3D_V1, lambda name: name),
    "mp3d": (mp3d_label_mapper, MP3D_TABLE, MP3D_V1, lambda name: MP3DAnnotation(name, name)),
}
REAL, PHANTOM, LEAKING = 2, 7, 9
WALL_X_M, BEHIND_WALL_X_M, LEAK_DEPTH_M = 2.0, 7.0, 4.0
#: ``instance -> (centre, half sizes)`` in ENU; 3 m and 2 m half sizes in y and z, so only depth decides.
BOXES = {REAL: ((WALL_X_M, 0.0, 0.9), (0.15, 3.0, 2.0)),
         PHANTOM: ((BEHIND_WALL_X_M, 0.0, 0.9), (0.15, 3.0, 2.0)),
         LEAKING: ((WALL_X_M, 0.0, 0.9), (0.15, 3.0, 2.0))}


class VerifiedVLM(FakeLLM):
    """Stands in for the verified VLM client: an identity, never asked anything in these tests."""

    def __init__(self, client):
        super().__init__()

    def health(self):
        return {"model": "vision-model", "digest": "sha256:0"}


def wall_frame(camera):
    """The instance ids and the depth of the wall frame (see the module docstring), at the camera's resolution."""
    k = camera.intrinsics
    ids = np.zeros((k.height, k.width), np.int32)
    depth = np.full(ids.shape, WALL_X_M, np.float32)
    ids[300:380, 100:180] = REAL
    ids[300:380, 300:380] = PHANTOM
    ids[150:250, 480:560] = LEAKING
    depth[150:180, 480:560] = LEAK_DEPTH_M      # the leaking chair's upper 30 of 100 rows: the room behind the wall
    return ids, depth


def perceive(benchmark, monkeypatch, **options):
    """The VLM policy as the adapter builds it, reset for a chair, after one perception step on the wall frame."""
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.services import llm
    monkeypatch.setattr(llm, "VerifiedLLMClient", VerifiedVLM)
    mapper_for, table, protocol, annotation = BENCHMARKS[benchmark]
    mapper, camera = mapper_for(), protocol.camera()
    source = GroundTruthSource(mapper, table, vocabulary=detector_vocabulary("rpt", mapper))
    source.begin_scene("scene", {i: annotation("chair") for i in BOXES}, {"chair": frozenset(BOXES)}, boxes=BOXES)
    policy, method = build_policy(arguments(agent="rpt", **options), mapper, defaults=method_defaults(protocol),
                                  ground_truth=source)
    policy.reset(ObjNavEpisode("scene/000000", "scene", protocol.benchmark, "val", "chair", camera,
                               protocol.actions(), protocol.max_steps), mapper.target_labels("chair"))
    ids, depth = wall_frame(camera)
    rgb = np.zeros(ids.shape + (3,), np.uint8)
    pose = AgentPose(0.0, 0.0, 0.0, 0.0)
    source.publish(rgb, ids, depth=depth, pose=pose, camera=camera)        # what HabitatObjNavEnv does every frame
    policy.perception.observe(ObjNavObservation(rgb, depth, pose, camera, "chair", 0))
    return policy, method


def reported(policy):
    """``{instance: (box, target mask)}`` of what the policy's perception step kept."""
    instance = policy.detector.last_instances_by_box
    masks = {instance[d.xyxy]: mask for d, mask in policy.perception.masks.items()}
    return {instance[d.xyxy]: (d.xyxy, masks.get(instance[d.xyxy])) for d in policy.perception.detections}


@pytest.mark.parametrize("benchmark", sorted(BENCHMARKS))
def test_the_vlm_policy_drops_a_chair_painted_through_a_wall_and_keeps_only_a_leaking_chairs_on_box_pixels(
        benchmark, monkeypatch):
    policy, method = perceive(benchmark, monkeypatch)
    assert isinstance(policy, RPTSearchPolicy) and isinstance(policy.perception, TargetStairCycle)
    assert isinstance(policy.detector, GroundTruthDetector) and isinstance(policy.segmenter, GroundTruthSegmenter)
    assert policy.detector.episode_scoped, "the VLM policy's detector answers for the target and stairs only"
    assert policy.detector.on_object_m == DEFAULT_ON_OBJECT_M > 0.0, "on by default, with no flag given"
    assert method["ground_truth"]["on_object_m"] == DEFAULT_ON_OBJECT_M and method["segmentation"]["enabled"] is True
    evidence = policy.perception.detector_evidence
    assert (evidence["off_object"], evidence["trimmed_to_object"], evidence["unjudged"]) == (1, 1, 0)
    kept = reported(policy)
    assert sorted(kept) == [REAL, LEAKING], "the phantom is not reported"
    box, mask = kept[REAL]
    assert box == (100.0, 300.0, 180.0, 380.0) and int(mask.sum()) == 80 * 80
    box, mask = kept[LEAKING]
    assert box == (480.0, 180.0, 560.0, 250.0), "the box shrinks to the on-box rows"
    assert int(mask.sum()) == 70 * 80 and mask[180:250, 480:560].all() and not mask[150:180].any()


@pytest.mark.parametrize("benchmark", sorted(BENCHMARKS))
def test_with_the_filter_off_the_same_frame_hands_the_vlm_policy_the_phantom_and_the_leaked_rows(
        benchmark, monkeypatch):
    """The control: ``--ground-truth-on-object-m 0`` reports the raw sensor, so the test above is not vacuous."""
    policy, method = perceive(benchmark, monkeypatch, ground_truth_on_object_m=0.0)
    assert policy.detector.on_object_m == 0.0 and method["ground_truth"]["on_object_m"] == 0.0
    kept = reported(policy)
    assert sorted(kept) == [REAL, PHANTOM, LEAKING]
    assert {instance: int(mask.sum()) for instance, (_, mask) in kept.items()} == {
        REAL: 80 * 80, PHANTOM: 80 * 80, LEAKING: 100 * 80}

