"""Host-only tests for the office presentation profile."""

import json
import os
import shutil
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from sparx_agency.tasks.planning.sjtu_internvla_n1.scripts import check_gpu_free, presentation
from sparx_agency.tasks.planning.vlas.internvla_n1.serve import laptop


def test_only_recognized_pcm_is_saved(tmp_path, monkeypatch):
    from scripts import hebrew_asr as cli

    pcm = b'\x01\x00' * 1600
    monkeypatch.setattr('scripts.hebrew_asr.load_recognizer', lambda device: (None, None))
    monkeypatch.setattr('scripts.hebrew_asr.utterances', lambda source, vad: iter([pcm, b'ignored']))
    monkeypatch.setattr('scripts.hebrew_asr.transcribe', lambda model, audio: 'transcript')
    monkeypatch.setattr('scripts.hebrew_asr.translate_timed', lambda text: SimpleNamespace(
        english='Door', translation_ms=4, error=None))
    audio, caption = tmp_path / 'command.wav', tmp_path / 'voice.json'
    cli.main(['--one-instruction', '--command-audio', str(audio), '--caption-file', str(caption)])
    with wave.open(str(audio)) as wav:
        assert wav.getparams()[:3] == (1, 2, 16000)
        assert wav.readframes(3200) == pcm
    data = json.loads(caption.read_text())
    assert data['translation_ms'] == 4 and data['decode_ms'] >= 0


def test_launcher_never_shares_the_card(tmp_path):
    path = Path(__file__).resolve().parents[1] / 'scripts/run_sjtu_n1.sh'
    result = subprocess.run(['bash', str(path), '--demo-4090'], text=True, capture_output=True,
                            env=dict(PATH=os.defpath, HOME=str(tmp_path), SJTU_SIM_GPU='1'), timeout=5)
    assert result.returncode and 'do not share' in result.stderr


def test_4090_requires_idle_desktop_gpu_and_reserve(monkeypatch):
    rows = {'name': [['NVIDIA GeForce RTX 4090']], 'memory.free': [['22500']], 'pid': []}
    monkeypatch.setattr(check_gpu_free, '_smi', lambda q, _: rows[q.split('=')[1]])
    monkeypatch.setattr(Path, 'read_text', lambda _: 'MemAvailable: 32000000 kB')
    assert check_gpu_free._voice_budget('4090-cold') == 0
    rows['name'] = [['NVIDIA GeForce RTX 4090 Laptop GPU']]
    assert check_gpu_free._voice_budget('4090-cold') == 1
    rows['pid'] = [['123']]
    assert check_gpu_free._voice_budget('4090-live', 123) == 0
    assert check_gpu_free._voice_budget('4090-live', 456) == 1
    rows['memory.free'] = [['800']]
    assert check_gpu_free._voice_budget('4090-live', 123) == 1


def test_selected_plans_must_match_runtime(tmp_path):
    engines = {}
    for key in (laptop.VISION_KEY, laptop.CONDITION_KEY, laptop.DENOISE_KEY):
        engines[key] = key + '.engine'
        (tmp_path / engines[key]).write_bytes(b'test')
        (tmp_path / (engines[key] + '.json')).write_text(json.dumps(
            dict(engine_key=key, gpu_name='desktop', sm=89, trt_version='10.1', precision='fp32')))
    (tmp_path / 'selected.json').write_text(json.dumps(dict(engines=engines)))
    assert laptop.selected_plans(tmp_path, ('desktop', 89, '10.1')) == tmp_path
    for runtime in [('other', 89, '10.1'), ('desktop', 120, '10.1'), ('desktop', 89, '10.2')]:
        with pytest.raises(ValueError, match='Rebuild'):
            laptop.selected_plans(tmp_path, runtime)


def test_shorter_schedule_requires_quality_and_latency(tmp_path):
    assert laptop.measured_steps(None) == 10
    report = tmp_path / 'steps.json'
    base = dict(steps=10, passed=True, p50_ms=25, p99_ms=30)
    metrics = dict(endpoint_err_m=0.01, traj_rel_l2=0.01)
    trial = dict(base, steps=8, p50_ms=20, metrics=metrics)
    for change, count in [({}, 8), ({'passed': False}, 10), ({'p50_ms': 25}, 10), ({'p99_ms': 31}, 10),
                          ({'metrics': dict(metrics, endpoint_err_m=0.03)}, 10),
                          ({'metrics': dict(metrics, traj_rel_l2=0.03)}, 10)]:
        report.write_text(json.dumps([base, dict(trial, **change)]))
        assert laptop.measured_steps(report) == count
    report.write_text(json.dumps([dict(base, passed=False), trial]))
    with pytest.raises(ValueError, match='baseline failed'):
        laptop.measured_steps(report)


def test_warmup_alone_is_not_a_presentation(tmp_path):
    (tmp_path / 'flight.mkv.json').write_text(json.dumps(dict(s1_trt=False, s2=True, elapsed=90)))
    with pytest.raises(RuntimeError, match='Incomplete'):
        presentation.render(tmp_path, 90)


@pytest.mark.skipif(not (shutil.which('ffmpeg') and shutil.which('ffprobe')), reason='needs FFmpeg')
def test_full_media_edit(tmp_path):
    presentation.check()
    (tmp_path / 'voice.json').write_text(json.dumps(dict(hebrew='\u05d3\u05dc\u05ea', english='Door',
                                                         decode_ms=49, translation_ms=3)))
    (tmp_path / 'flight.mkv.json').write_text(json.dumps(dict(s1_trt=True, s2=True, frames=15,
                                                             elapsed=1, camera_frames=12)))
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'sine=duration=0.6:sample_rate=16000',
                    '-f', 'lavfi', '-i', 'testsrc2=size=1920x788:rate=15:duration=1',
                    '-map', '0:a', str(tmp_path / 'command.wav'), '-map', '1:v', '-c:v', 'ffv1',
                    str(tmp_path / 'flight.mkv')], check=True, timeout=30)
    presentation.render(tmp_path, 1)
    subprocess.run(['ffmpeg', '-xerror', '-v', 'error', '-i', str(tmp_path / 'presentation.mp4'),
                    '-f', 'null', '-'], check=True, timeout=30)
