"""CPU-only experiment safeguards."""
from types import SimpleNamespace

import pytest

from scripts import run_mp3d_conversion as trial


@pytest.mark.parametrize('ids', [[], ['1'], ['X7HyMhZNoso/96'], ['X7HyMhZNoso/000096'] * 2])
def test_invalid_starts_are_not_a_full_run(ids):
    """Reject missing, unpadded or duplicate keys. O(episodes)."""
    with pytest.raises(ValueError):
        trial.selection(SimpleNamespace(full=False, ids=None, episodes=ids))
    with pytest.raises(ValueError):
        trial.selection(SimpleNamespace(full=True, split='train'))


@pytest.mark.parametrize('block', ['baseline', 'cognav_cc'])
@pytest.mark.parametrize('sam', ['native', 'ultralytics'])
def test_training_trial_uses_frozen_start_list_and_services(block, sam, tmp_path, monkeypatch):
    """Keep the detector, budget, services and closing fixed in all four cells. O(1)."""
    monkeypatch.setenv('LLM_ANSWERS_REPLAY', 'not-live')
    monkeypatch.setenv('MP3D_NATIVE_MOBILE_SAM', 'wrong')
    env = trial.environment(trial.REPO, 'train', sam)
    assert not env.get('LLM_ANSWERS_REPLAY') and not env.get('LLM_ANSWERS_RECORD')
    assert env['SEED'] == '17' and env['VALIDATE_STARTS'] == '1' and env['EXCLUDE_UNREACHABLE'] == '0'
    assert env['LLM_NUM_CTX'] == '8192' and env['DETECTOR_BACKEND'] == 'ascent'
    assert ('MP3D_NATIVE_MOBILE_SAM' in env) == (sam == 'native')
    assert env['SEGMENTER_DEVICE'] == 'cuda:0' and env['SPLIT'] == 'train'
    args = SimpleNamespace(block=block, split='train', full=False, ids=None, episodes=['17DRP5sb8fy/000017'])
    cmd = trial.command(tmp_path, trial.REPO, args, trial.selection(args), 1)
    assert '--shard-episodes' not in cmd and '--resume' not in cmd
    assert cmd[cmd.index('--episodes-per-scene') + 1] == '18'
    assert trial.read(tmp_path / 'ids.json') == args.episodes
    policy = trial.read(tmp_path / 'policy.json')
    assert policy['frontier_lifecycle'] == {'partition': block, 'micro_frontier_pruning': False}
    assert policy['target_closing']['method'] == 'ascent'
