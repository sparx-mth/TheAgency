"""Ground truth behind the released ASCENT actor: what its detector and mask calls receive, and what the run records."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from sparx_agency.core.mapping.detection.ascent_vocabulary import COCO, GOALS
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError
from sparx_agency.core.planning.objnav.labels.datasets.mp3d import mp3d_label_mapper
from sparx_agency.core.planning.objnav.types.pose import AgentPose
from sparx_agency.tasks.planning.objnav_benchmark_runtime.detector_options import PERCEPTION_GROUND_TRUTH
from sparx_agency.tasks.planning.objnav_benchmark_runtime.ground_truth.mp3d_categories import MP3D_TABLE, MP3DAnnotation
from sparx_agency.tasks.planning.objnav_benchmark_runtime.ground_truth.perception import (
    GROUND_TRUTH_BACKEND, GroundTruthDetector, GroundTruthSegmenter)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.ground_truth.source import GroundTruthSource
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native import pipeline
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.ground_truth import (
    GroundTruthClients, native_name)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import MP3D_V1
from sparx_agency.tasks.planning.objnav_benchmark_runtime.policy_factory import build_policy, detector_vocabulary
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_ascent_preset import PRESETS, NativeHost
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_ground_truth_perception import arguments

MAPPER = mp3d_label_mapper()


class Boxes:
    """The release's ``ObjectDetections.from_json`` with its float32 boxes, without Torch."""

    @classmethod
    def from_json(cls, data, image_source=None):
        self = cls()
        self.boxes, self.phrases = np.array(data['boxes'], np.float32), data['phrases']
        self.logits, self.image_source = np.array(data['logits']), image_source
        return self


def scene(annotations, goals):
    source = GroundTruthSource(MAPPER, MP3D_TABLE, vocabulary=detector_vocabulary('rpt', MAPPER))
    source.begin_scene('house', {i: MP3DAnnotation(raw, cls) for i, (raw, cls) in annotations.items()}, goals)
    detector = GroundTruthDetector(source, 64, on_object_m=0.0, episode_scoped=True)
    return source, GroundTruthClients(detector, GroundTruthSegmenter(detector), Boxes)


def published(source, **instances):
    ids = np.zeros((480, 640), np.int32)
    for name, (x1, y1, x2, y2) in instances.items():
        ids[y1:y2, x1:x2] = int(name[1:])
    rgb = np.random.default_rng(len(instances)).integers(256, size=(480, 640, 3), dtype=np.uint8)
    source.publish(rgb, ids)
    return rgb, ids


def pixels(box):
    return (box * np.array([640, 480, 640, 480])).tolist()  # map_controller.py:754


@pytest.mark.parametrize('category', sorted(GOALS))
def test_every_category_uses_one_name_ascent_accepts_from_the_detector_it_reads_it_from(category):
    name, closed = native_name(category)
    assert name in GOALS[category].split('|')
    assert closed == (name in COCO) == any(n in COCO for n in GOALS[category].split('|'))


def test_a_table_is_reported_once_and_never_again_by_the_mixed_retry():
    source, clients = scene({1: ('coffee table', 'table'), 2: ('chair', 'chair'), 3: ('stairs', 'stairs')},
                            {'table': frozenset({1}), 'chair': frozenset({2})})
    clients.begin_episode('table')
    rgb, _ = published(source, i1=(101, 200, 307, 333), i2=(400, 100, 480, 300), i3=(500, 0, 640, 200))
    assert clients.closed.predict(rgb).phrases == ['dining table']
    assert clients.open.predict(rgb, caption='chair . stair .').phrases == ['stair']
    assert clients.counts['frames'] == 1


def test_a_native_mask_request_returns_the_instances_own_pixels_in_the_release_dtype():
    source, clients = scene({1: ('chair', 'chair'), 2: ('chair', 'chair')}, {'chair': frozenset({1, 2})})
    clients.begin_episode('chair')
    rgb, ids = published(source, i1=(101, 200, 307, 333), i2=(151, 211, 201, 301))  # 2 occludes part of 1
    found = clients.closed.predict(rgb)
    for instance, box in zip((1, 2), found.boxes):
        mask = clients.masks.segment_bbox(rgb, pixels(box))
        assert mask.dtype == np.uint8 and set(np.unique(mask)) == {0, 1}
        np.testing.assert_array_equal(mask, ids == instance)
    with pytest.raises(ObjNavInternalError, match='did not report'):
        clients.masks.segment_bbox(rgb, [10., 10., 50., 50.])


def test_an_instance_the_publisher_left_out_and_another_category_are_not_targets():
    source, clients = scene({1: ('chair', 'chair'), 2: ('chair', 'chair'), 3: ('sofa', 'sofa')},
                            {'chair': frozenset({1}), 'sofa': frozenset({3})})
    clients.begin_episode('chair')
    rgb, _ = published(source, i2=(0, 0, 100, 100), i3=(200, 0, 300, 100))
    assert not clients.closed.predict(rgb).phrases and not clients.open.predict(rgb).phrases


def test_ground_truth_never_answers_for_an_image_the_simulator_did_not_publish():
    source, clients = scene({1: ('chair', 'chair')}, {'chair': frozenset({1})})
    clients.begin_episode('chair')
    rgb, _ = published(source, i1=(0, 0, 100, 100))
    with pytest.raises(ObjNavInternalError, match='not the simulator'):
        clients.closed.predict(rgb[..., ::-1])


def test_only_the_three_perception_clients_are_replaced():
    _, clients = scene({}, {})
    maps = SimpleNamespace(_coco_object_detector=1, _object_detector=2, _mobile_sam=3, _itm='BLIP-2', _ram='RAM++')
    clients.install(maps)
    assert (maps._coco_object_detector, maps._object_detector, maps._mobile_sam) == (
        clients.closed, clients.open, clients.masks)
    assert (maps._itm, maps._ram) == ('BLIP-2', 'RAM++')


@pytest.mark.parametrize('preset,closing', [('ascent', 'ascent'), ('ascent-legacy-closing', 'legacy')])
def test_the_factory_gives_the_oracle_to_the_native_actor_and_records_both(monkeypatch, preset, closing):
    monkeypatch.setattr(pipeline, 'NativePipeline', NativeHost)
    source = GroundTruthSource(MAPPER, MP3D_TABLE, vocabulary=detector_vocabulary('rpt', MAPPER))
    args = arguments(agent='rpt', detector_backend='ascent', policy_config=PRESETS / (preset + '.json'))
    policy, method = build_policy(args, MAPPER, defaults={'body_height_m': 0.88, 'body_radius_m': 0.18}, ground_truth=source)
    assert policy.detector is None and policy.segmenter is None and policy.ascent.ground_truth.detector.source is source
    assert method['target_closing']['method'] == closing and ('ascent_closing' in method) == (closing == 'ascent')
    assert method['perception'] == PERCEPTION_GROUND_TRUTH and method['publishable'] is False
    assert method['ground_truth_semantics'] is True and method['detector_url'] is None
    assert method['detector']['metadata']['backend'] == method['segmenter']['metadata']['backend'] == GROUND_TRUTH_BACKEND
    assert method['ground_truth']['min_pixels'] == 64 and method['ground_truth']['on_object_m'] == 0.25
    assert method['detector']['metadata']['detector_config']['judge_beyond_range'] is True
    assert method['blip2']['match_head'] == 'itc' and method['llm']['backend'] == 'blip2'
    json.dumps(method)


@pytest.mark.parametrize('box_forward_m,reported', [(3.0, False), (8.0, True)])
def test_a_label_painted_past_the_depth_range_counts_only_if_the_object_stands_there(box_forward_m, reported):
    """MP3D paints chairs on far walls. ASCENT would walk to one: beyond range it reads the box AT the range limit."""
    source, _ = scene({1: ('chair', 'chair')}, {'chair': frozenset({1})})
    source.boxes = {1: ((box_forward_m, 0.0, 0.88), (0.5, 0.5, 0.5))}
    ids = np.zeros((480, 640), np.int32)
    ids[230:250, 310:330] = 1
    rgb = np.zeros((480, 640, 3), np.uint8)
    source.publish(rgb, ids, depth=np.full((480, 640), np.inf, np.float32), pose=AgentPose(0., 0., 0., 0.), camera=MP3D_V1.camera())
    strict = GroundTruthDetector(source, 64, episode_scoped=True, judge_beyond_range=True)
    legacy = GroundTruthDetector(source, 64, episode_scoped=True)
    for detector in (strict, legacy):
        detector.set_episode_prompts(('chair',))
    assert bool(strict.detect(rgb)) is reported
    assert legacy.detect(rgb) and 'judge_beyond_range' not in legacy.health()['metadata']['detector_config']
