import json

import pytest

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import frontier_cap_comparison as cap
from sparx_agency.tasks.planning.objnav_benchmark_runtime.provenance import check_frozen_configuration


def test_two_view_lock_changes_only_the_cap_and_rejects_replanning_drift(tmp_path):
    ids = ['s/1', 's/2']
    source = tmp_path/'ref'/'three_view'/'s'
    source.mkdir(parents=True)
    state = dict(mode='three_view', score_gain=.15)
    policy = dict(adaptation=dict(frontier_lifecycle=state, replan_steps=6),
                  frontier_search=dict(lifecycle=state, views=dict(max_frames=3, min_gain=.02)))
    original = dict(method=policy, policy=policy, selected_episode_ids=ids, source_sha256='before')
    (source/'run.json').write_text(json.dumps({'config': original}))
    out = tmp_path/'new'
    out.mkdir()
    lock = cap.scene_lock(out, tmp_path/'ref', 's', 'after')
    expected = cap.expected_config(tmp_path/'ref', 's', 'after')
    assert expected['method']['frontier_search']['views'] == dict(max_frames=2, min_gain=.02)
    assert expected['policy']['adaptation']['frontier_lifecycle'] == dict(state, view_cap=2)
    check_frozen_configuration(expected, lock, expected_episode_ids=ids)
    expected['method']['adaptation']['replan_steps'] += 1
    with pytest.raises(ValueError, match='Frozen configuration changed'):
        check_frozen_configuration(expected, lock, expected_episode_ids=ids)
    assert json.loads((source/'run.json').read_text())['config'] == original


def test_two_view_resume_keeps_only_the_committed_prefix_and_rejects_third_panels(tmp_path):
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.provenance import freeze_configuration
    ids = ['s/1', 's/2']
    dest = tmp_path/'s'
    dest.mkdir()
    config = {'selected_episode_ids': ids}
    lock = tmp_path/'config.json'
    freeze_configuration(config, lock, development_note='test')
    (dest/'run.json').write_text(json.dumps(dict(config=config)))
    event = {'frames':['a','b'], 'poses':[[0],[1]]}
    search = dict(calls=1, nodes={'1':dict(history=[event])})
    row = dict(episode_id=ids[0], scene_id='s', target_category='chair', steps=10, success=True, spl=.7,
               termination='stop', agent_error=None, agent_info={'policy': {
                   'frontier_search': search, 'exploration_fallback': {'stats': {}}}})
    journal = dest/'episodes.jsonl'
    valid = json.dumps(row)+'\n'
    journal.write_text(valid+'{"interrupted":')
    targets = dict.fromkeys(ids, 'chair')
    assert list(cap.checkpoint_rows(dest, ids, lock, targets)) == ids[:1]
    assert journal.read_text() == valid and next(dest.glob('episodes.torn-*')).read_text() == '{"interrupted":'
    event.update(frames=['a','b','c'], poses=[[0],[1],[2]])
    journal.write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError, match='invalid two-view submission'):
        cap.checkpoint_rows(dest, ids, lock, targets)


def test_three_way_report_reuses_archived_rows_and_requires_all_new_ids(tmp_path):
    ref = tmp_path/'ref'
    ref.mkdir()
    ids = [f's/{n}' for n in range(64)]
    row = dict(target='chair', SR=1, SPL=.5, steps=20, calls=4, service_failures=0)
    data = {i: row for i in ids}
    original = json.dumps({'episodes': {'gain008': data, 'three_view': data}})
    (ref/cap.REFERENCE_RESULTS).write_text(original)
    actual = dict(data)
    actual[ids[0]] = dict(row, SR=0, SPL=0, steps=40, calls=1)
    with pytest.raises(ValueError, match='all 64'):
        cap.publish(tmp_path, ref, ids, {ids[0]:actual[ids[0]]})
    assert not (tmp_path/'comparison.md').exists()
    cap.publish(tmp_path, ref, ids, actual)
    summary = json.loads((tmp_path/'comparison.json').read_text())
    two = summary['arms']['two_view']
    assert two['SR'] == 63/64 and two['SPL'] == 31.5/64
    assert two['calls_per_100'] == pytest.approx(100*(63*4+1)/(63*20+40))
    assert summary['reused'] == ['gain008', 'three_view'] and (ref/cap.REFERENCE_RESULTS).read_text() == original
