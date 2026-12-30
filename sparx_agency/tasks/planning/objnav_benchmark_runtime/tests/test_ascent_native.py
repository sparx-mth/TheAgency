"""Cheap contract checks. Real inference and direct-actor replays are separate experiments."""
import base64
from copy import deepcopy
import json
import random
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from sparx_agency.core.planning.objnav.types.actions import DiscreteAction as A
from sparx_agency.tasks.mapping.scene_graph.serve.contract import ASCENT_JPEG, decode_frame
from sparx_agency.tasks.planning.objnav_benchmark_runtime.inference_trace import native_exchange
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.comparison import (
    compare_frames, exchanges, integrated)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.evidence import (
    ObservedScores, array_id, memory_state)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.pipeline import (
    NativePipeline, PENDING, _owned_action)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.reference import check_target_config
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.protocol import MP3D_V1
from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.http_detector import HttpDetector


@pytest.mark.parametrize('similarity,expected', [(-.1, 0.), (.21, .21), (1.01, 1.), (float('nan'), None)])
def test_shared_frontier_itc(monkeypatch, similarity, expected):
    from sparx_agency.core.planning.object_search.frontier_views.scoring import ask_frontier
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native import pipeline

    client = object.__new__(NativePipeline)
    client.url, client.timeout_s = 'http://localhost:18093', 10
    views = [np.full((3, 4, 3), i, np.uint8) for i in (10, 20)]

    def encode(sheet, quality):
        assert quality == 90
        np.testing.assert_array_equal(sheet, np.concatenate(views, axis=1))
        return 'encoded'

    def post(url, json, timeout):
        assert url == client.url + '/frontier_itc' and timeout == 10
        assert json == dict(image='encoded', method='cosine', txt='Seems like there is a chair ahead.')
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {'response': similarity})

    monkeypatch.setattr(pipeline, 'import_module', lambda name: SimpleNamespace(image_to_str=encode))
    monkeypatch.setattr(pipeline.requests, 'post', post)
    if expected is None:
        with pytest.raises(ValueError, match='similarity'):
            ask_frontier(client, 'chair', views)
    else:
        assert ask_frontier(client, 'chair', views) == expected


def test_composed_target_settings_cannot_drift_from_vlfm():
    settings = dict(coco_threshold=.8, non_coco_threshold=.4, text_prompt='Seems like there is a target_object ahead.',
                    object_map_erosion_size=5, pointnav_policy_path='third_party/vlfm/data/pointnav_weights.pth',
                    depth_image_shape=[224, 224])
    check_target_config(settings)
    for field in settings:
        with pytest.raises(RuntimeError, match=field):
            check_target_config({**settings, field: None})


def test_score_observer_only_counts_reads_not_writes_or_diagnostics():
    scores = ObservedScores([.12])
    assert scores.current == .12 and not scores.reads
    assert scores[0] == scores[0] == .12
    scores[0] = .21
    assert scores.current == .21 and scores.reads == [.12, .12]
    scores.reads = []
    scores[0] = .30
    assert not scores.reads


def test_jpeg_channel_convention_is_scoped_to_ascent():
    rgb = np.random.default_rng(45).integers(256, size=(96, 128, 3), dtype=np.uint8)
    original = rgb.copy()
    _, reference = cv2.imencode('.jpg', rgb, [cv2.IMWRITE_JPEG_QUALITY, 90])
    client = HttpDetector('http://localhost', ('chair',))
    client._identity = {'metadata': {'backend': 'ascent', 'wire': ASCENT_JPEG}}
    actual, _ = client._frame(rgb)
    assert actual == reference.tobytes()
    pixels = cv2.imdecode(reference, cv2.IMREAD_ANYCOLOR)
    assert pixels is not None
    np.testing.assert_array_equal(decode_frame(actual, ascent=True), pixels)
    client._identity = {'metadata': {'backend': 'yolo_world'}}
    ordinary, _ = client._frame(rgb)
    assert ordinary != actual and not np.array_equal(decode_frame(ordinary)[:, :, ::-1], pixels)
    np.testing.assert_array_equal(original, rgb)
    client.session.close()


def _wire():
    image = np.full((4, 4, 3), 123, np.uint8)
    _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    body = json.dumps(dict(image=base64.b64encode(buffer).decode(), method='cosine', txt='full view'))
    return dict(path='/blip2itm', status=200, server_inputs=dict(decoded=array_id(image), tensor=array_id(image)),
                **native_exchange('/blip2itm', body, {'response': .3}))


def test_wire_evidence_cannot_be_inferred_from_the_frontier_vlm_or_client():
    event = _wire()
    frontier = dict(path='/api/chat', reply='not a target check')
    assert exchanges([event, frontier]) == exchanges([event])
    with pytest.raises(ValueError, match='BLIP'):
        exchanges([frontier])
    event['server_inputs']['tensor'] = None
    with pytest.raises(ValueError, match='network input'):
        exchanges([event])
    event['server_inputs']['decoded']['sha256'] = 'different pixels'
    with pytest.raises(ValueError, match='different image'):
        exchanges([event])
    event.pop('server_inputs')
    with pytest.raises(ValueError, match='missing server evidence'):
        exchanges([event])


def test_unequal_stage_not_masked_by_equal_outcome():
    stream = [dict(step=0, wire=[], mode='navigate', delegated=False, stop=False, reads=[],
                   rejection=None, memory='original', distance=.8, action='MOVE_FORWARD')]
    assert not compare_frames(stream, deepcopy(stream))['mismatches']
    for key, value in [('stop', True), ('memory', 'new'), ('reads', [.2]), ('distance', .8000000001),
                       ('exploration_proposal', 'LOOK_UP')]:
        changed = [dict(stream[0], **{key: value})]
        assert compare_frames(stream, changed)['mismatches'] == {key: [0]}
    with pytest.raises(ValueError, match='empty streams'):
        compare_frames([], [])
    with pytest.raises(ValueError, match='after native'):
        integrated(dict(native_action='STOP', delegated=False, detector={'skipped': True}, segmentation=[]),
                   [_wire()], 'MOVE_FORWARD')


def test_whole_four_column_cloud_and_cell_grids_are_compared():
    m = SimpleNamespace(last_target_coord=np.array([1., 0.]), clouds={'chair': np.array([[1., 0., 0., .3]])},
                        _map=np.zeros((3, 3), bool), _disabled_object_map=np.eye(3, dtype=bool))
    original = memory_state(m)
    m.clouds['chair'][0, 3] = .4
    assert memory_state(m)['clouds'] != original['clouds']
    m._disabled_object_map = np.fliplr(m._disabled_object_map)
    assert memory_state(m)['disabled'] != original['disabled']
    assert memory_state(m)['disabled_cells'] == original['disabled_cells']


def test_actor_history_never_accepts_an_overridden_native_stop():
    pipeline = object.__new__(NativePipeline)
    pipeline.actor = SimpleNamespace(history_action=[[PENDING]], _pitch_angle=[0], _pitch_angle_offset=30)
    pipeline.legacy, pipeline.pending = False, True
    pipeline.emitted(A.LOOK_DOWN)
    assert pipeline.actor.history_action == [[int(A.LOOK_DOWN)]] and pipeline.actor._pitch_angle == [-30]
    with pytest.raises(RuntimeError, match='No pending'):
        pipeline.emitted(A.LOOK_DOWN)
    pipeline.pending = True
    pipeline.actor.history_action[0].append(int(A.STOP))
    with pytest.raises(RuntimeError, match='overridden'):
        pipeline.emitted(A.MOVE_FORWARD)


@pytest.mark.parametrize('mode,index,goal,climbing,initializing,delegated', [
    ('stair_or_pitch', A.LOOK_UP, False, False, False, True),
    ('stair_or_pitch', A.LOOK_UP, True, False, False, False),
    ('stair_or_pitch', A.LOOK_UP, False, False, True, False),
    ('stair_or_pitch', A.MOVE_FORWARD, True, True, False, True),
    ('stair_or_pitch', A.STOP, False, True, False, False),
    ('initialize', A.TURN_LEFT, True, False, True, False),
    ('navigate', A.MOVE_FORWARD, True, False, False, False),
    ('navigate', A.STOP, True, False, False, False),
    ('explore', A.STOP, False, False, False, False),
    ('explore', A.TURN_RIGHT, False, False, False, False),
])
def test_motor_ownership_does_not_turn_search_into_target_navigation(mode, index, goal, climbing, initializing, delegated):
    memory = SimpleNamespace(has_object=lambda name: goal)
    maps = SimpleNamespace(_object_map=[memory], _target_object=['chair'], _climb_stair_over=[not climbing],
                           _done_initializing=[not initializing])
    actor = SimpleNamespace(evidence=SimpleNamespace(mode=mode, delegated=False), _map_controller=maps,
                            _pitch_angle=[0], _pitch_angle_offset=30, history_action=[[int(index)]])
    action = _owned_action(actor, int(index), -30)
    if not delegated:
        assert action == index and actor.history_action == [[int(index)]] and actor._pitch_angle == [0]
        return
    assert action is None and actor.evidence.delegated and actor.history_action == [[PENDING]]
    pipeline = object.__new__(NativePipeline)
    pipeline.actor, pipeline.pending, pipeline.legacy = actor, True, False
    pipeline.emitted(A.TURN_LEFT)
    assert actor.history_action == [[int(A.TURN_LEFT)]] and actor._pitch_angle == [-30]


def test_ascent_rng_is_independent_of_random_draws_by_search():
    pipeline = object.__new__(NativePipeline)
    pipeline._np_state = np.random.RandomState(100).get_state()
    pipeline._random_state = random.Random(100).getstate()
    outer_np, outer_py = np.random.get_state(), random.getstate()
    with pipeline._random_stream():
        first = np.random.rand()
        random.random()
    with pipeline._random_stream():
        second = np.random.rand()
    np.testing.assert_array_equal([first, second], np.random.RandomState(100).rand(2))
    np.testing.assert_equal(np.random.get_state(), outer_np)
    assert random.getstate() == outer_py


def test_native_protocol_does_not_relabel_other_benchmarks():
    native = MP3D_V1.with_ascent_runtime()
    assert native.reference_habitat_sim_version == native.reference_habitat_lab_version == '0.3.1'
    assert MP3D_V1.reference_habitat_sim_version == '0.2.4' and native.protocol_id != MP3D_V1.protocol_id
    assert native.actions() == MP3D_V1.actions() and native.camera() == MP3D_V1.camera()
    assert native.evaluation_settings() == MP3D_V1.evaluation_settings()
