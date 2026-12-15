"""Small paired-study fixtures: no simulator, network, or model needed."""
import csv
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import gt_yolo_scene as driver
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_diagnostics import (
    POSE_FIELDS, episode, failure_mode, recording)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_maps import HouseGrid
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_report import publish


def grid():
    return HouseGrid(np.array([0, 0]), 1., np.array([0., 3.]), np.ones((2, 1, 3), bool))


def test_traffic_ignores_turns_and_counts_returns_per_episode_and_storey():
    poses = [(x+.1,.1,z) for x,z in [(0,0),(0,0),(1,0),(0,0),(0,3),(0,0),(1,0),(1,0)]]
    a, r = grid().traffic(poses)
    assert a[:,0,:].tolist() == [[3,2,0],[1,0,0]]
    assert r.sum() == 3 and grid().traffic(poses[:2])[1].sum() == 0


def test_navmesh_raster_uses_world_axes_and_does_not_merge_stacked_floors():
    tris = []
    for h in (0., 3.):
        a,b,c,d = [(x,h,z) for x,z in ((-10,-5),(0,-5),(0,5),(-10,5))]
        tris.extend([a,b,c, a,c,d])
    house = HouseGrid.from_mesh(tris, 1.)
    assert house.mask.sum(axis=(1,2)).tolist() == [100,100]
    assert np.allclose(house.origin, [-6,-1])


def journal():
    # Two discovery IDs, reverse physical floor order. The spawn-centred map starts 1 m west of house origin.
    result = dict(origin=np.array([-1.,0.]), resolution_m=1., shape=np.array([1,4]), floor_ids=[7,1])
    for slot, indices in enumerate(([1,2,3], [1,1,2])):
        p = f'slot_{slot}_observed_'
        for key, values in dict(steps=[0,1,2], offsets=[0,1,2,3], index=indices, values=[0,100,0]).items():
            result[p+key] = np.array(values)
    return result


def test_coverage_uses_free_navmesh_intersection_all_floors_and_detection_cutoff():
    g = grid(); g.mask[0,0,1] = False
    atlas = [{7:3.,1:0.}]*3
    assert g.coverage(journal(), atlas, 0) == 40  # 2 stacked cells seen / 5 navigable
    assert g.coverage(journal(), atlas, 2) == 60  # a once-free cell is not forgotten


def test_office_cohort_is_pinned_not_resampled_or_silently_replaced(tmp_path, monkeypatch):
    spec = driver.read(driver.OFFICE_COHORT)
    scene, seed, count = driver.DEFAULT_SCENE, driver.DEFAULT_SEED, driver.DEFAULT_COUNT
    ids = spec['episode_ids']
    assert len(ids) == len(set(ids)) == count == 50 and all(i.startswith(scene+'/') for i in ids)
    pool = ids + [scene+'/000999']
    rows = {i: SimpleNamespace(source_episode_id=i, category='chair', start_position=(0, 1, 2),
                               start_rotation_wxyz=(1, 0, 0, 0)) for i in pool}
    expected = [dict(episode_id=i, source_id=i, target='chair', start_position=[0, 1, 2],
                     start_rotation_wxyz=[1, 0, 0, 0]) for i in ids]
    payload = json.dumps(expected, sort_keys=True, separators=(',', ':')).encode()
    path = tmp_path/'fixture.json'
    path.write_text(json.dumps(dict(spec, identity_sha256=hashlib.sha256(payload).hexdigest())))
    monkeypatch.setattr(driver, 'OFFICE_COHORT', path)
    assert driver.cohort_episodes(scene, seed, count, pool[::-1], rows) == expected
    with pytest.raises(ValueError, match='no substitutions'):
        driver.cohort_episodes(scene, seed, count, pool[1:], rows)
    for attribute, changed in (('category', 'bed'), ('start_position', (1, 1, 2)), ('start_rotation_wxyz', (0, 0, 1, 0))):
        with monkeypatch.context() as patch:
            patch.setattr(rows[ids[0]], attribute, changed)
            with pytest.raises(ValueError, match='differ from the frozen'):
                driver.cohort_episodes(scene, seed, count, pool, rows)
    # A custom count still samples without depending on any local office manifest.
    path.unlink()
    custom = driver.cohort_episodes(scene, seed, 2, pool, rows)
    assert len(custom) == 2 and driver.cohort_episodes(scene, seed, 2, pool[::-1], rows) == custom


def test_driver_orders_arms_freezes_controls_and_does_not_launch_analysis_only(monkeypatch, tmp_path):
    from pathlib import Path
    log = []; ds = SimpleNamespace(episodes_dir=Path('/test/data'), scenes_dir=Path('/test/scenes'))
    monkeypatch.setitem(vars(driver), 'MP3DDataset', lambda *a, **kw: ds)
    def prep(args, ds, root):
        assert args.scene_id == 'house' and args.episodes == 50
        driver.freeze(root/'manifest.json', {'scene':'house'})
        return {'scene':'house'}, None
    monkeypatch.setattr(driver, 'prepare', prep)
    monkeypatch.setattr(driver, 'checked_arm', lambda root, arm, man: log.append(('check',arm)))
    monkeypatch.setattr(driver, 'launch', lambda root, arm, *rest: log.append(('run',arm)))
    monkeypatch.setattr(driver, 'analyze', lambda *args: log.append(('report',)))
    args = ['--scene-id','house','--output',str(tmp_path)]
    driver.main(args)
    assert log == [('run','gt'),('check','gt'),('run','yolo'),('check','yolo'),('report',)]
    log.clear(); driver.main(args+['--analyze-only'])
    assert log == [('check','gt'),('check','yolo'),('report',)]
    with pytest.raises(ValueError, match='Frozen input'):
        driver.freeze(tmp_path/'manifest.json', {'scene':'other'})


def test_launcher_uses_explicit_ids_and_same_policy_for_both_arms(tmp_path, monkeypatch):
    ids = ['house/000009', 'house/000012']; man = dict(episodes=[{'episode_id':s} for s in ids],scene='house',model='vision',seed=17)
    for name in ('LLM_ANSWERS_RECORD','LLM_ANSWERS_REPLAY'):
        monkeypatch.delenv(name, raising=False)
    calls = []; monkeypatch.setattr(driver.subprocess,'run',lambda cmd, **kw: calls.append((cmd,kw['env'])))
    ds = Mock(spec=driver.MP3DDataset, episodes_dir=tmp_path/'data', scenes_dir=tmp_path/'scenes')
    for arm in ('gt','yolo'):
        driver.launch(tmp_path, arm, man, ds)
    for (cmd, env), arm in zip(calls, ('ground-truth','service')):
        assert cmd[cmd.index('--episode-ids')+1:] == ids and '--scene' in cmd and '--record-log-only' in cmd
        assert '--full-records' in cmd and env['OBJNAV_DURABLE_RECORDINGS'] == '1'
        assert cmd[cmd.index('--perception')+1] == arm and env['SEGMENTATION'] == '0'
        assert cmd[cmd.index('--policy-config')+1] == str(tmp_path/'policy.json')
    assert '--detector-backend' not in calls[0][0] and 'yolo_world' in calls[1][0]


def test_pair_guards_reject_policy_or_reset_drift():
    params = {k: {} for k in ('protocol','kinematics','dataset','source_sha256','seed','renderer','navmesh_by_scene','agent_converter','evaluation')}
    pose = [0,0,0,0,0]; a = dict(params,method={'detector':'gt','routing':'rigid'}); b = dict(params,method={'detector':'yolo','routing':'rigid'})
    driver.paired_controls((a,[],[pose]), (b,[],[pose]))
    with pytest.raises(ValueError, match='pose mismatch'):
        driver.paired_controls((a,[],[pose]),(b,[],[[0,0,0,1,0]]))
    with pytest.raises(ValueError, match='routing'):
        driver.paired_controls((a,[],[pose]),(dict(b,method={'routing':'other'}),[],[pose]))


def test_completed_arm_rejects_duplicate_rows_wrong_targets_and_wrong_headings(tmp_path):
    eid = 'house/000000'; root = tmp_path/'gt'; rec = recording(root,eid); rec.mkdir(parents=True)
    ids = [eid]; e = dict(episode_id=eid,target='chair',start_position=[-1,0,-3],start_rotation_wxyz=[1,0,0,0])
    manifest = dict(episodes=[e],scene='house',seed=17,model='vision',dataset={},navmesh_area_m2=6.)
    method = dict(detector={'metadata':dict(backend='ground_truth',detector_config=dict(min_pixels=64,on_object_m=.25))},
                  pipeline_variant='rpt',segmentation={'enabled':False},llm_identity={'model':'vision','digest':'fixture'})
    cfg = dict(method=method,scenes=['house'],dataset={},split='val',seed=17,recording=dict(enabled=True,video=False),
               selected_episode_ids=ids,episode_ids=ids,starts_validated=True,excluded_unreachable_episode_ids=[],
               perception='ground-truth',navmesh_by_scene={'house':{'navigable_area_m2':6.}},
               lean_records=False,checkpoint_protocol='artifacts-before-score/v1')
    (root/'run.json').write_text(json.dumps(dict(finished_utc='done',n_episodes=1,config=cfg)))
    (root/'summary.json').write_text('{}')
    for name in ('steps.jsonl','map_journal.npz','episode.json','metrics.json'):
        (rec/name).touch()
    pose = 'step,x,y,z,yaw,camera_pitch\n0,3,1,0,0,0\n'; (rec/'trajectory.csv').write_text(pose)
    row = dict(episode_id=eid,target_category='chair',scene_id='house',termination='stop',agent_error=None)
    path = root/'episodes.jsonl'; line = json.dumps(row)+'\n'; path.write_text(line)
    assert driver.checked_arm(tmp_path,'gt',manifest)[2] == [[3,1,0,0,0]]
    path.write_text(line*2)
    with pytest.raises(ValueError,match='duplicate'):
        driver.checked_arm(tmp_path,'gt',manifest)
    path.write_text(json.dumps(dict(row,target_category='bed')))
    with pytest.raises(ValueError,match='wrong scene, goal'):
        driver.checked_arm(tmp_path,'gt',manifest)
    path.write_text(line); (rec/'trajectory.csv').write_text(pose.replace('0,3,1,0,0,0','0,3,1,0,1,0'))
    with pytest.raises(ValueError,match='pose mismatch'):
        driver.checked_arm(tmp_path,'gt',manifest)


class Replay:
    def __init__(self):
        self.env = self; self.target = SimpleNamespace(accepts=lambda label: label=='chair')
    def obs(self):
        return SimpleNamespace(step=self.t, pose=SimpleNamespace(**dict(zip(POSE_FIELDS,self.poses[self.t]))))
    def begin(self, eid):
        self.t = 0; self.poses = [[x, .1, 0., 0., 0.] for x in (.1,1.1,.1,.1)]
        return self.obs()
    def step(self, action):
        self.t += 1; self.episode_over = self.t==3
        return self.obs()
    def boxes(self, obs):
        return [((10,10,20,20),1)] if self.t==1 else []
    def range_m(self, obs, instance):
        return 4.25


def test_replay_and_report_use_detection_frame_and_judge_each_lock_once(tmp_path):
    eid = 'house/000001'; root=tmp_path/'gt'; rec=recording(root,eid); rec.mkdir(parents=True)
    (rec/'episode.json').write_text(json.dumps(dict(episode_id=eid,scene='house',target='chair')))
    replay=Replay(); replay.begin(eid); trace=[]
    with (rec/'trajectory.csv').open('w') as f:
        w=csv.writer(f); w.writerow(('step',*POSE_FIELDS,'distance_to_goal_m'))
        for t, pose in enumerate(replay.poses):
            w.writerow([t,*pose,7-t])
            if t==3:
                continue
            box = (10,10,20,20) if t==1 else (0,0,2,2)
            method = dict(floor_id=1,floor_atlas={'floors':[{'id':7,'elevation_m':3.},{'id':1,'elevation_m':0.}]},
                          control_counters={'frontier_vlm':[1,1,3][t]}, perception={'observation_step':t},
                          detections=[dict(label='chair',confidence=.9,xyxy=box)],
                          target_closing=dict(locked=True,started_step=0,last_seen_step=0,bbox=[0,0,2,2]))
            trace.append(dict(step=t, pose=dict(zip(POSE_FIELDS,pose)), method=method,
                              decision={'action':'STOP' if t==2 else 'MOVE_FORWARD'}))
    (rec/'steps.jsonl').write_text('\n'.join(map(json.dumps,trace)))
    np.savez(rec/'map_journal.npz', **journal())
    cfg=dict(method={'adaptation':{'detection_confidence':.3}})
    row=dict(episode_id=eid,scene_id='house',target_category='chair',steps=3,distance_to_goal_m=4.,success=False,spl=0.,termination='stop')
    stats, entries, returns, _ = episode(root,'gt',row,cfg,grid(),replay)
    assert (stats['locks'],stats['false_locks'],stats['revisits'],stats['vlm_calls']) == (1,1,1,3)
    assert (stats['first_report_dtg_m'],stats['first_detection_dtg_m'],stats['first_detection_range_m']) == (7,6,4.25)
    assert stats['coverage_pct'] < stats['end_coverage_pct'] and stats['failure_mode']=='false_stop'
    by={'gt':[stats], 'yolo':[dict(stats,arm='yolo',first_detection_range_m=None)]}
    totals=dict.fromkeys(by, (entries,returns)); manifest=dict(episodes=[{'episode_id':eid}],scene='house',seed=17,navmesh_area_m2=6)
    publish(tmp_path/'report',manifest,grid(),totals,by)
    summary=driver.read(tmp_path/'report/summary.json')
    assert summary['groups']['gt']['successes']['steps'] is None and summary['paired_mean_difference']['first_detection_range_m_n']==0
    assert all((tmp_path/'report'/im).read_bytes().startswith(b'\x89PNG') for im in summary['images'])
    with pytest.raises(ValueError, match='unpaired'):
        publish(tmp_path/'report',manifest,grid(),totals,dict(by,yolo=[]))


@pytest.mark.parametrize('visible,matched,mode', [(0,0,'step_limit_target_not_visible'),(3,0,'step_limit_target_missed'),(3,2,'step_limit_after_detection')])
def test_timeout_is_not_always_a_missed_detection(visible,matched,mode):
    assert failure_mode({'success':False,'termination':'step_limit'},visible,matched)==mode
