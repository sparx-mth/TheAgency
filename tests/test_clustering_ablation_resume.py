"""Calibration resumes must not reuse frozen metadata for a different selection."""
import importlib
import json
from pathlib import Path
import sys
from typing import Any

import pytest


@pytest.mark.parametrize('completed_per_attempt', [1, 5])
def test_calibration_resume_uses_distinct_selection_directory(tmp_path, monkeypatch, completed_per_attempt):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    runner: Any = importlib.import_module('run_clustering_ablation')
    scene = 'test_scene'
    manifest = {
        'manifest_sha256': 'fixture', 'total_episodes': 12, 'scene_counts': {scene: 12},
        'episodes': [{'scene_id': scene, 'episode_id': f'{scene}/{i:06d}'} for i in range(12)],
    }
    monkeypatch.setattr(runner, 'ensure_manifest', lambda *args, **kwargs: manifest)
    monkeypatch.setattr(runner, 'validate_manifest', lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, 'discover_mp3d_episodes_dir', lambda *args: tmp_path)
    monkeypatch.setattr(runner, 'discover_mp3d_scenes_dir', lambda *args: tmp_path)
    monkeypatch.setattr(runner, 'discover_interpreter', lambda *args: Path(sys.executable))
    monkeypatch.setattr(runner.ServiceManager, 'start', lambda self: {})
    monkeypatch.setattr(runner.ServiceManager, 'stop', lambda self: None)
    hardware = runner.HardwareSnapshot('test', 24000, 12000, 12000, 64000, 16000, 48000, 24)
    monkeypatch.setattr(runner, 'probe_hardware', lambda *args: hardware)
    attempts = []

    def interrupted_calibration(**kwargs):
        assert kwargs['sample_resources'] is True
        folder = kwargs['worker_dir']
        selection = list(kwargs['episode_ids'])
        folder.mkdir(parents=True, exist_ok=True)
        metadata = folder / 'run.json'
        if metadata.exists():
            assert json.loads(metadata.read_text()) == selection, 'frozen selection collision'
        metadata.write_text(json.dumps(selection))
        attempts.append((folder, selection))
        for episode_id in selection[:completed_per_attempt]:
            kwargs['checkpoint'].append({'scene_id': scene, 'episode_id': episode_id,
                                         'clustering_block': 'baseline', 'dry_run': False})
        raise InterruptedError('simulated interruption after durable calibration records')

    monkeypatch.setattr(runner, '_run_mp3d_chunk', interrupted_calibration)
    output = tmp_path / 'run'
    argv = ['--output', str(output), '--blocks', 'baseline', '--skip-report']
    for _ in range(2):
        with pytest.raises(InterruptedError, match='simulated interruption'):
            runner.main(argv)
    assert attempts[0][0] != attempts[1][0]
    assert scene in attempts[1][0].name
    assert attempts[1][1][0] == manifest['episodes'][completed_per_attempt]['episode_id']
    rows = [json.loads(line) for line in (output / 'baseline' / 'episodes.jsonl').read_text().splitlines()]
    assert len({row['episode_id'] for row in rows}) == 2 * completed_per_attempt
