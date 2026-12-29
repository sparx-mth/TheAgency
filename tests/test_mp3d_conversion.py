"""CPU-only experiment safeguards."""
from types import SimpleNamespace

import pytest

from scripts import mp3d_acquisition_probe as acquisition
from scripts import mp3d_conversion_report as report
from scripts import run_mp3d_conversion as trial
from scripts.mp3d_train_views import queries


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


def test_primary_only_even_with_merged_copies(tmp_path):
    """Never consume a merged scene twice or descend into attempts. O(files)."""
    names = ['A/episodes.jsonl', 'A/shard_0/episodes.jsonl', 'A/shard_1/episodes.jsonl',
             'B/episodes.jsonl', 'attempts/C/episodes.jsonl']
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert list(report.primary(tmp_path)) == [tmp_path / name for name in names[1:4]]
    (tmp_path / 'A/shard_2').mkdir()
    with pytest.raises(ValueError, match='Missing shard'):
        list(report.primary(tmp_path))


def test_paired_flips_and_mismatched_starts():
    """Do not hide losses at constant SR or silently use an intersection. O(episodes)."""
    row = dict(category='chair', scene='scene', start=[1, 2, 3, 0, 0], protocol='locked',
               success=True, spl=.5, steps=7, wall_s=2, stop='target', calls=3)
    fail = dict(row, success=False, spl=0., stop='budget')
    before = {'a': row, 'b': fail}
    after = {'b': dict(row, spl=.25), 'a': fail}
    result = report.paired(before, after)
    assert result['gains'] == ['b'] and result['losses'] == ['a']
    assert result['before']['spl'] == .25 and result['after']['spl'] == .125
    assert result['shared_wins'] == 0 and result['shared_spl_delta'] is None
    common = report.paired({'same': row}, {'same': dict(row, spl=.75)})
    assert common['shared_wins'] == 1 and common['shared_spl_delta'] == .25
    for invalid in ({'a': row}, dict(after, a=dict(row, category='bed')),
                    dict(after, b=dict(row, start=[1, 2, 4, 0, 0]))):
        with pytest.raises(ValueError):
            report.paired(before, invalid)


def test_replay_not_last_endpoint_or_forgiven_boundary():
    """Offline substitution is at t=499 with strict distance, never t=500. O(steps)."""
    poses = [dict(step=i, distance_to_goal_m=1., path_length_m=10.) for i in range(501)]
    poses[499].update(distance_to_goal_m=.099, path_length_m=8.)
    assert report.replay_gain(poses, 4.) == .5
    poses[499]['distance_to_goal_m'] = 0.
    assert report.replay_gain(poses, 4.) == .5
    poses[499]['distance_to_goal_m'] = .1
    poses[500]['distance_to_goal_m'] = .01
    assert report.replay_gain(poses, 4.) is None
    with pytest.raises(ValueError):
        report.replay_gain(poses[1:], 4.)


def test_receipt_requires_final_stop_but_never_relabels_a_limit():
    """Legacy step limits are valid historical records, not new budget wins. O(1)."""
    row = dict(episode_id='scene/000000', steps=500, action_counts={'STOP': 0}, stop_called=False)
    c = dict(counts={'stops': 0}, phase='SEARCH')
    assert report.stop_kind(row, c, False) == 'limit'
    with pytest.raises(ValueError):
        report.stop_kind(row, c, True)
    c['counts']['last_step_stops'] = 1
    c['phase'] = 'LAST_STEP'
    row.update(stop_called=True, action_counts={'STOP': 1})
    assert report.stop_kind(row, c, True) == 'budget'
    for changed in (dict(row, steps=499), dict(row, action_counts={'STOP': 0})):
        with pytest.raises(ValueError):
            report.stop_kind(changed, c, True)
    c['counts']['stops'] = 1
    with pytest.raises(ValueError):
        report.stop_kind(row, c, True)


def test_full_run_requires_disclosure_and_matching_release(monkeypatch, tmp_path):
    """Refuse changed labels before reading scores or launching hardware. O(1)."""
    args = SimpleNamespace(full=True, split='val', note='')
    with pytest.raises(ValueError, match='disclosure'):
        trial.selection(args)
    args.note = 'Selected on development controls; historical validation inspected.'
    assert trial.selection(args) is None
    root = tmp_path / 'run'
    worker = root / 'scene'
    worker.mkdir(parents=True)
    (worker / 'episodes.jsonl').touch()
    frozen = {'scene/000000': 'chair'}
    trial.save(tmp_path / 'targets.json', frozen)
    trial.save(tmp_path / 'receipt.json', dict(selection='full', development_note=args.note,
                                               targets_sha256=report.digest(frozen)))
    trial.save(worker / 'run.json', dict(finished_utc='done', config={
        'method': {'ascent_closing': {'stop_on_last_step': True}}}))
    monkeypatch.setattr(report, 'signature', lambda *a: 'checked')
    monkeypatch.setattr(report, 'released_targets', lambda cfg: {'scene/000000': 'sink'})
    with pytest.raises(ValueError, match='selection changed'):
        report.records(root)


def test_ambiguous_views_and_duplicate_detections_are_not_hits():
    """Unjudged visibility is not a negative; duplicates cannot raise recall. O(boxes)."""
    box = [1, 2, 5, 6]
    present = dict(focus='shower', eligible=['shower'], painted=['shower'], refs={'shower': [box]}, file='a')
    uncertain = dict(present, file='b', focus='bathtub', refs={'bathtub': [box]})
    negative = dict(uncertain, file='c', painted=['bathtub'])
    assert list(queries([negative, uncertain, present])) == [('shower', 'visible', present),
                                                             ('shower', 'negative', negative)]
    claim = dict(box=box, score=.9)
    rows = [dict(row, role=role, category=cat, proposals={'test': [claim, claim]})
            for cat, role, row in queries([present, negative])]
    result = acquisition.summarize(rows)['shower']['test']
    assert result['matched_boxes'] == 1 and result['precision'] == .25 and result['view_recall'] == 1
    assert result['negative_claim'] == 1 and result['competing'] == 2
