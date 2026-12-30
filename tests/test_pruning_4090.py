"""Offline campaign rehearsals. All journals and Git destinations are pytest temporaries."""
import gzip
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
integrity: Any = import_module('pruning_integrity')
sup: Any = import_module('pruning_supervisor')
runner: Any = import_module('run_mp3d_ascent_pruning_4090')
from sparx_agency.tasks.planning.objnav_benchmark_runtime.inference_trace import seal_steps, trace_action
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_ascent_pair import row


def test_trace_and_recovery(tmp_path):
    folder = tmp_path/'off/room/shard_0'
    folder.mkdir(parents=True)
    r = row(0,False,True,1)
    plan = dict(source='test',targets={r['episode_id']:'chair'})
    checkpoint = folder/'episodes.jsonl'
    checkpoint.touch()
    integrity.recover(tmp_path,runner.ARMS,plan)
    assert not checkpoint.exists() and list(folder.glob('empty-before-metadata-*'))
    runner.save(folder/'run.json',dict(config=dict(source_sha256='test',selected_episode_ids=list(plan['targets']))))
    checkpoint.write_text(json.dumps(r)+'\n{"in_progress":')
    integrity.recover(tmp_path,runner.ARMS,plan)
    assert list(folder.glob('episodes.torn-*')) and checkpoint.read_text()==json.dumps(r)+'\n'
    assert integrity.checkpoint_counts(tmp_path,runner.ARMS,{}) == {'off':1,'on':0}
    with checkpoint.open('a') as stream:
        stream.write(json.dumps(r)+'\n')
    with pytest.raises(ValueError):
        integrity.recover(tmp_path,runner.ARMS,plan)
    with pytest.raises(ValueError):
        integrity.checkpoint_counts(tmp_path,runner.ARMS,{})


def test_action_trace_is_lossless_and_transport_faults_are_distinct(tmp_path, monkeypatch):
    import requests
    def send(session, request, **kwargs):
        return SimpleNamespace(status_code=200,json=lambda:dict(message=dict(content='not JSON')))
    monkeypatch.setattr(requests.Session,'send',send)
    with trace_action(SimpleNamespace(frontier_gaps=None)) as audit:
        requests.post('http://localhost:11461/api/chat',json=dict(model='test',messages=[dict(role='user',content='text',images=['private'])]))
    assert requests.Session.send is send
    assert 'private' not in json.dumps(audit) and audit['http'][0]['reply']=='not JSON'
    for failed in (False,True):
        if failed:
            audit['http'].append(dict(path='/segment',status=503,seconds=1))
        raw = json.dumps(dict(step=0,decision=dict(action='STOP'),pose={},method={},frontier_geometry={},audit=audit))+'\n'
        (tmp_path/'steps.jsonl').write_text(raw)
        error = seal_steps(tmp_path,SimpleNamespace(steps=1,episode_id='fixture',agent_error=None))
        assert bool(error) is failed
        with gzip.open(tmp_path/'steps.jsonl.gz','rt') as stream:
            assert stream.read()==raw


@pytest.mark.parametrize('bad_off', [False,True])
def test_transition_only_after_validation(tmp_path, monkeypatch, bad_off):
    calls = []
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    monkeypatch.setattr(sys,'argv',['test','--jobs','2'])
    monkeypatch.setattr(runner,'prepare',lambda: {})
    monkeypatch.setattr(runner,'recover',lambda *_:None)
    monkeypatch.setattr(runner.rt,'manifest_sha256',lambda *_:pytest.fail('unexpected Ollama manifest'))
    monkeypatch.setattr(runner.rt,'private_server',lambda *args:pytest.fail('unexpected Ollama server'))
    monkeypatch.setattr(runner,'HAB',Path(sys.executable))
    monkeypatch.setattr(runner.rt,'BIN',Path(sys.executable))
    monkeypatch.setattr(runner,'environment',lambda:dict(ASCENT_PY=sys.executable))
    monkeypatch.setattr(runner.shutil,'disk_usage',lambda *_:SimpleNamespace(free=100*2**30))
    monkeypatch.setattr(runner,'lock_frontier_model',lambda: calls.append('calibration') or 'fixture')
    monkeypatch.setattr(runner,'launch',lambda arm,*args:calls.append('launch '+arm))
    def collect(plan,arm,model):
        calls.append('validate '+arm)
        if bad_off and arm=='off':
            raise ValueError('incomplete')
        return {},{'matched':True}
    monkeypatch.setattr(runner,'collect',collect)
    monkeypatch.setattr(runner,'report',lambda *_:calls.append('analysis'))
    if bad_off:
        with pytest.raises(ValueError,match='incomplete'):
            runner.main()
        assert calls==['calibration','launch off','validate off']
    else:
        runner.main()
        assert calls==['calibration','launch off','validate off','launch on','validate on','analysis']
        calls.clear()
        runner.main()
        assert calls==['calibration','validate off','validate on','analysis']


def test_report_and_invalid_pair_gates(tmp_path, monkeypatch):
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    monkeypatch.setattr(runner,'COUNT',4)
    ids = ['a/1','a/2','b/1','b/2']
    plan = dict(revision='TEST',scenes={'a':2,'b':2},targets=dict.fromkeys(ids,'chair'),release=dict(mobile_sam_revision='test'))
    pairs = {}
    for arm in runner.ARMS:
        pairs[arm]={}
        for n,i in enumerate(ids):
            ok = n==0 if arm=='off' else n==1
            r = dict(success=ok,spl=.5*ok,soft_spl=.5*ok,steps=1,path_m=1.,dtg_m=0. if ok else 4.,
                     calls=1,wrong_stop=not ok,failed_stop=not ok,failed_calls=0,gaps=int(arm=='on'),
                     probed=int(arm=='on'),cells_settled=0,wall_s=1.,termination='stop',vlm_requests=1,
                     vlm_s=.1,start=[0.]*5,start_m=1.)
            pairs[arm][i]=r
            folder=tmp_path/arm/i[0]/'shard_0'
            rec=runner.recording(folder,i)
            rec.mkdir(parents=True)
            routes = ('/dfine', '/gdino', '/ram', '/mobile_sam', '/blip2itm', '/frontier_itc')
            audit=dict(http=[dict(path=p,status=200,seconds=.1) for p in routes],probes=[])
            (rec/'steps.jsonl').write_text(json.dumps(dict(step=0,pose={},method=dict(state='test'),decision=dict(action='STOP'),frontier_geometry={},audit=audit))+'\n')
            seal_steps(rec,SimpleNamespace(steps=1,episode_id=i,agent_error=None))
            with (folder/'episodes.jsonl').open('a') as stream:
                print(json.dumps(dict(episode_id=i,agent_info=dict(policy={}))),file=stream)
    a,b=pairs.values()
    with pytest.raises(ValueError,match='2195 matched'):
        runner.report(plan,{},b)
    b[ids[0]]['error']='fixture error'
    with pytest.raises(ValueError,match='Agent errors'):
        runner.report(plan,a,b)
    del b[ids[0]]['error']
    b[ids[0]]['start'][0]=3
    with pytest.raises(ValueError,match='pose mismatch'):
        runner.report(plan,a,b)
    b[ids[0]]['start'][0]=0
    runner.report(plan,a,b)
    stats=runner.read(tmp_path/'comparison.json')['paired']
    assert stats['spl_permutation_p']==stats['mcnemar_p']==1
    assert stats['to_success']==[ids[1]] and stats['to_failure']==[ids[0]]
    assert (tmp_path/'audit.md').exists() and (tmp_path/'scenes.svg').exists()


def test_publication_uses_local_bare_remote_only(tmp_path,monkeypatch):
    repo=tmp_path/'source'
    repo.mkdir()
    dest=tmp_path/'isolated.git'
    def git(*args):
        subprocess.run(['git',*args],check=True,cwd=repo,capture_output=True)
    git('init','-b',sup.BRANCH)
    git('init','--bare',str(dest))
    git('config','user.name','test')
    git('config','user.email','test@example.invalid')
    git('remote','add','origin',str(dest))
    for doc,text in zip(sup.DOCS,('in-progress\nPending.','- [ ] 062-ascent-pruning\n## Done\ntext','# Test\n## [Unreleased]\ntext')):
        (repo/doc).parent.mkdir(parents=True,exist_ok=True)
        (repo/doc).write_text(text+'\n')
    git('add','--','docs','CHANGELOG.md'); git('commit','-m','fixture')
    root=tmp_path/'fixture';root.mkdir()
    monkeypatch.setattr(sup,'REPO',repo)
    monkeypatch.setattr(sup,'ROOT',root)
    monkeypatch.setattr(sup,'STATE',root/'status.json')
    rev=sup.git('rev-parse','HEAD')
    for f in sup.FILES:
        (root/f).write_text('{}\n')
    ids=[str(i) for i in range(2195)]
    runner.save(root/'experiment.json',dict(targets=dict.fromkeys(ids,'fixture')))
    runner.save(root/'comparison.json',dict(valid_pairs=len(ids),errors={}))
    (root/'episodes.csv').write_text('episode_id\n'+'\n'.join(ids)+'\n')
    runner.save(root/'analysis.validated',dict(revision=rev,bundle=integrity.bundle_hash(root,sup.FILES)))
    (root/'episodes.csv').write_text('bad\n')
    with pytest.raises(ValueError,match='artifact drift'):
        sup.finish(rev)
    (root/'episodes.csv').write_text('episode_id\n'+'\n'.join(ids)+'\n')
    sup.finish(rev)
    assert runner.read(root/'published.json')['remote']==sup.git('rev-parse','HEAD')
    assert sup.git('ls-remote','origin','refs/heads/'+sup.BRANCH).split()[0]==sup.git('rev-parse','HEAD')
    assert 'fixture' not in sup.git('ls-tree','-r','--name-only','HEAD')
    assert not sup.git('status','--porcelain')


def test_held_spawn_inventory_keeps_its_own_frame():
    import numpy as np
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.recording import EpisodeRecorder
    world = SimpleNamespace(grid=np.zeros((8,8)),origin_x=1.,origin_y=2.,resolution=.1)
    node = SimpleNamespace(rows=np.array([6]),cols=np.array([5]),parts=1,goal_cells=[(5,6)],
                           part_sizes=(1,),size_cells=1,floor_id=0)
    search = SimpleNamespace(nodes={1:node},inventory_step=10,anchored=True,
                             registry=SimpleNamespace(by_id={1:SimpleNamespace(retired=-1,born=0)}))
    rec = object.__new__(EpisodeRecorder)
    rec.policy = SimpleNamespace(frontiers=search,last_world=world,mapping=SimpleNamespace(floor_id=0))
    before = rec._geometry_at(10)
    world.grid = np.zeros((3,3))
    rec.policy._spawn_paused=True
    held = rec._geometry_at(30)
    assert held['held_from_step']==10 and held['shape']==[8,8]
    assert held['nodes']==before['nodes'] and held['nodes'][0]['cells']==[53]
    search.nodes[1]=SimpleNamespace(**vars(node))
    with pytest.raises(ValueError,match='identity changed'):
        rec._geometry_at(31)
    rec.policy._spawn_paused=False
    search.inventory_step=32
    with pytest.raises(ValueError,match='coordinates'):
        rec._geometry_at(32)


def test_unapproved_resume_rejected(tmp_path):
    migration = import_module('pruning_recorder_migration')
    plan = dict(source='expected')
    folder = tmp_path/'on/room/shard_0'
    with pytest.raises(ValueError,match='Source drift'):
        migration.shard_plan(tmp_path,folder,plan,dict(config=dict(source_sha256='other')))
    meta = dict(config=dict(source_sha256='expected'),resumes=[dict(config_changes={'kinematics':{}})])
    with pytest.raises(ValueError,match='Unexpected resume changes'):
        migration.shard_plan(tmp_path,folder,plan,meta)


def test_detect_nonzero_exit_without_reacting_to_old_faults(tmp_path,monkeypatch):
    monkeypatch.setattr(sup,'ROOT',tmp_path)
    path=tmp_path/'launcher.log'
    path.write_text('[pool] end   a/shard_0 exit 1 after 0.4 h\n')
    offsets={path:path.stat().st_size}
    sup.log_faults(offsets)
    with path.open('a') as f:
        print('[pool] end   b/shard_2 exit -9 after 0.4 h',file=f)
    with pytest.raises(RuntimeError,match='exit -9'):
        sup.log_faults(offsets)

