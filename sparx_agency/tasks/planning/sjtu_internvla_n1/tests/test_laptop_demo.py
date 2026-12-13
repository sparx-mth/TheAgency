"""The presentation and plan checks must work without ROS, Docker or CUDA."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from sparx_agency.tasks.planning.sjtu_internvla_n1.demo_captions import caption_strip
from sparx_agency.tasks.planning.sjtu_internvla_n1.ros2.demo_observer import decision_caption, route_markers
from sparx_agency.tasks.planning.vlas.internvla_n1.serve.laptop import (
    CONDITION_KEY, DENOISE_KEY, VISION_KEY, selected_plans,
)


def test_native_markers_follow_committed_world_xyz_and_clear_on_stop():
    points = [(1., 2., 1.2), (1.5, 2.3, 1.2)]
    line, end = route_markers(points)
    assert 'LINE_STRIP' in line and 'SPHERE' in end
    assert line.count('point {') == len(points)
    assert all('visibility:GUI' in m and 'x:1.50000 y:2.30000 z:1.20000' in m for m in (line, end))
    assert 'DELETE_ALL' in route_markers([])[0]
    assert route_markers([points[0], (float('nan'), 0., 1.)]) == route_markers([])


def test_slow_only_and_unverified_curves_do_not_claim_trt():
    assert 'TRT' not in decision_caption({'action': 'TURN_LEFT', 's1_ms': 40})
    data = {'from_curve': True, 'traj_pts': 33, 'traj_m': 1.9, 'pixel_goal': [213, 400]}
    assert 'unconfirmed' in decision_caption(data)
    assert 'S1 (TRT): 33 points, 1.90 m' in decision_caption(dict(data, s1_backend='tensorrt'))


@pytest.mark.parametrize('bad,message', [({'SJTU_SIM_GPU': '1'}, 'do not share'),
                                         ({'SKIP_GPU_CHECK': '1'}, 'do not share'),
                                         ({'N1_SERVER_CMD': 'false'}, 'unset N1_SERVER_CMD')])
def test_demo_rejects_unsafe_launch_modes(bad, message):
    script = Path(__file__).resolve().parents[1] / 'scripts/run_sjtu_n1.sh'
    env = dict(PATH=os.defpath, HOME=str(Path.home()), **bad)
    result = subprocess.run(['bash', str(script), '--demo-laptop'], env=env, text=True,
                            capture_output=True, timeout=5)
    assert result.returncode != 0 and message in result.stderr


def test_laptop_server_requires_selected_plans_and_matching_sidecars(tmp_path):
    keys = (VISION_KEY, CONDITION_KEY, DENOISE_KEY)
    with pytest.raises(FileNotFoundError):
        selected_plans(tmp_path)
    (tmp_path / 'selected.json').write_text(json.dumps({'engines': {k: k + '.engine' for k in keys}}))
    for k in keys:
        (tmp_path / (k + '.engine')).write_bytes(b'test')
        meta = tmp_path / (k + '.engine.json')
        meta.write_text(json.dumps({'engine_key': k, 'sm': 120, 'trt_version': '11.1.0.106'}))
    assert selected_plans(tmp_path) == tmp_path
    (tmp_path / (DENOISE_KEY + '.engine.json')).write_text(json.dumps({'engine_key': 'wrong', 'sm': 120,
                                                                      'trt_version': '11.1.0.106'}))
    with pytest.raises(ValueError):
        selected_plans(tmp_path)


def test_caption_strip_contains_both_texts_without_covering_the_route(tmp_path):
    path = tmp_path / 'voice.json'
    path.write_text(json.dumps({'hebrew': '\u05d4\u05d7\u05d3\u05e8', 'english': 'Enter the room.'}))
    strip = caption_strip(path, 1280)
    assert strip.shape == (68, 1280, 3)
    assert strip[:34, -100:].max() == 255 and strip[34:, 245:440].max() == 255


