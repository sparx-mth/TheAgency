import json

import pytest

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import ascent_loss698 as run
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import arm_scores, save, worker_manifest
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_loss698_results import publish_progress, verify_trace
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_loss698_publish import publish as publish_commit
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_diagnostics import recording
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_ascent_pair import IDS, config, journal, row, trial


def test_journal_before_run_manifest_is_pending_then_counted_once(tmp_path):
    plan = trial(tmp_path); directory = tmp_path/'ascent/room'
    (directory/'run.json').unlink(); journal(tmp_path,'ascent',[])
    pending = arm_scores(tmp_path, plan, 'ascent', {})
    assert pending == {} and publish_progress(tmp_path, plan, pending, 'running')['pending'] == len(IDS)
    assert (tmp_path/'still_failed_ids.txt').read_text() == ''
    save(directory/'run.json', {'config': config(plan,'ascent')})
    journal(tmp_path,'ascent',[row(0,False,True,23)])
    with (directory/'episodes.jsonl').open('ab') as f:
        f.write(b'{"in_flight":')
    rows = arm_scores(tmp_path, plan, 'ascent', {}); status = publish_progress(tmp_path, plan, rows, 'running')
    assert list(rows) == [IDS[0]] and status['failures'] == status['scored'] == 1 and status['pending'] == 3
    assert status['metrics']['target_stops_outside_zone'] == 1 and (tmp_path/'still_failed_ids.txt').read_text() == IDS[0]+'\n'
    with pytest.raises(ValueError, match='did not finish'):
        arm_scores(tmp_path,plan,'ascent',{},final=True)
    save(directory/'summary.json', {})
    with pytest.raises(ValueError, match='uncommitted final row'):
        arm_scores(tmp_path,plan,'ascent',{})


@pytest.mark.parametrize('state', ['nonempty','finished','final','malformed'])
def test_never_trust_rows_or_finish_without_valid_metadata(tmp_path,state):
    (tmp_path/'episodes.jsonl').write_bytes(b'{}\n' if state == 'nonempty' else b'')
    if state == 'finished': save(tmp_path/'summary.json',{})
    if state == 'malformed': (tmp_path/'run.json').write_text('!')
    with pytest.raises((FileNotFoundError,json.JSONDecodeError)):
        worker_manifest(tmp_path, final=state=='final')


def test_busy_reference_and_gpu_do_not_launch_or_contact_services(tmp_path,monkeypatch):
    plan = {'native_lock':str(tmp_path/'run.lock'), 'native':str(tmp_path), 'ids':IDS}
    save(tmp_path/'status.json', {'phase':'running','scored':1})
    monkeypatch.setattr(run.subprocess, 'check_output', lambda *a, **k: pytest.fail('must not probe the GPU'))
    assert 'waiting' in run.idle_reason(plan)
    save(tmp_path/'status.json', {'phase':'complete','scored':len(IDS)})
    monkeypatch.setattr(run.subprocess, 'check_output', lambda *a, **k: '12345\n')
    assert 'compute clients' in run.idle_reason(plan)


def test_recorded_safety_stop_is_not_an_out_of_zone_target_stop(tmp_path):
    rec = recording(tmp_path, IDS[0]); rec.mkdir(parents=True)
    step = {'step':0, 'method':{'target_closing':{'method':'ascent','trace':{'step':0,'takeover':'spawn_priority'}}},
            'command':{'info':{'kind':'SAFE_HALT'}}, 'decision':{'action':'STOP'}}
    (rec/'steps.jsonl').write_text(json.dumps(step)+'\n')
    score = {'success':False,'wrong_stop':False,'steps':1,'termination':'stop'}
    assert verify_trace(tmp_path,IDS[0],score)['last_kind'] == 'SAFE_HALT'
    step['command']['info'] = {'kind':'target_stop','gate':'close_range','track_id':1}
    (rec/'steps.jsonl').write_text(json.dumps(step)+'\n')
    with pytest.raises(ValueError, match='owner mismatch'):
        verify_trace(tmp_path,IDS[0],score)
    assert verify_trace(tmp_path,IDS[0],dict(score,wrong_stop=True))['last_kind'] == 'target_stop'


def test_incomplete_or_errored_run_never_reaches_git(tmp_path, monkeypatch):
    save(tmp_path/'trial.json', {})
    monkeypatch.setattr(run.subprocess, 'check_output', lambda *a, **k: pytest.fail('must not invoke Git'))
    for phase, scored, errors in [('running',698,[]),('validated',697,['missing'])]:
        save(tmp_path/'status.json', dict(phase=phase, scored=scored, completed=698, pending=0, error_ids=errors))
        with pytest.raises(ValueError, match='not 698 validated episodes'):
            publish_commit(tmp_path,tmp_path,'results','private-branch','old')
