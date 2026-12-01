import csv
import json
from unittest import TestCase

import numpy as np

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.hard400_metrics import publish, switches
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.hard400_plan import ARMS, MODELS, allocate, key
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.hard400_set import HERE, choose, path_regions
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.hard400_snapshot import paired_churn, rate_interval


def test_frozen_inputs_and_work_partition():
    ids=json.loads((HERE/'sets/hard400_v1.json').read_text()); meta=json.loads((HERE/'sets/hard400_v1.meta.json').read_text())
    with (HERE/'sets/hard400_v1.csv').open() as f: rows=list(csv.DictReader(f))
    assert len(ids)==len(set(ids))==400 and set(ids).isdisjoint(meta['excluded_tuning_ids'])
    assert len(meta['scenes'])==8 and len(meta['targets'])==21 and sum(meta['failure_votes'].values())==400
    assert sum(int(r['failures'])>0 for r in rows)==meta['any_failure'] and meta['multi_region']>200
    assert sorted(ids)==sorted(r['episode'] for r in rows)
    assert all(float(r['geodesic_m'])>=3 for r in rows)
    jobs=allocate(ids); assert jobs==allocate(reversed(ids))
    assert sorted(i for j in jobs for i in j['ids'])==sorted(ids)
    assert len({(j['scene'],j['shard']) for j in jobs})==len(jobs)
    assert sum(len(j['ids']) for j in jobs if j['wave']=='canary')==4
    assert all(1<=len(j['ids'])<=12 and all(i.split('/')[0]==j['scene'] for i in j['ids']) for j in jobs)
    assert 400*len(ARMS)*len(MODELS)==3200


def test_failure_enrichment_not_just_distance_and_no_padding():
    sample=[dict(episode=f's/{i}',scene='s',failures=int(i>1),difficulty=1/(1+i)) for i in range(5)]
    assert [r['episode'] for r in choose(reversed(sample),3,1,3)]==['s/2','s/3','s/4']
    with TestCase().assertRaises(ValueError): choose(sample,6,1,10)


def test_regions_use_actual_polygon_and_floor_not_endpoint_room_or_aabb():
    strip=lambda x,z: np.asarray([(x,0,z),(x+1,0,z),(x+1,1,z),(x,1,z)],np.float32)
    pts=np.asarray([[0.,0.,-.5],[2.,0.,-.5]])
    assert path_regions(pts, [(3,strip(0,0)),(4,strip(1,0)),(5,strip(0,3))])==2
    assert path_regions(pts,[(3,strip(0,0)),(3,strip(1,0))])==1


def event(step, i, ids=(1,2), x=0., floor=0):
    return dict(step=step,pose=dict(x=x,y=0),command={'info':{'frontier_id':i}},
                method=dict(floor_id=floor,search={'frontier_nodes':[dict(id=k,state='scored') for k in ids]}))


def test_only_consecutive_live_target_flips_are_a_damping_candidate():
    ledger={'2':{'history':[{'step':0},{'step':1}]}}
    c=switches([event(0,1),event(1,2),event(2,1)],ledger)
    assert (c['adjacent_follow'],c['switches'],c['still_live_switch'],c['live_reversal'],c['post_upgrade_switch'])==(2,2,2,1,2)
    forced=switches([event(0,1),event(1,2,(2,)),event(2,1)],{'1':{'retired_step':1}})
    assert forced['forced_switch']==1 and forced['live_reversal']==0
    assert not switches([event(0,1),event(1,None),event(2,2)],ledger)['switches']
    assert not switches([event(0,1),event(1,2),event(2,1,x=1)],ledger)['rapid_reversal']
    assert not switches([event(0,1),event(1,2,floor=1)],ledger)['switches']


def test_partial_results_never_fabricate_400_pairs(tmp_path):
    m={'n':400,'targets':{'s/0':'chair'}}
    p=tmp_path/'audit'/key(MODELS[0])/'baseline';p.mkdir(parents=True)
    (p/'row.json').write_text(json.dumps(dict(model=MODELS[0],arm='baseline',episode_id='s/0',target='chair')))
    result=publish(tmp_path,m)
    assert result[MODELS[0]]['pairs']==0 and result[MODELS[0]]['audited']['baseline']==1
    assert '0/400' in (tmp_path/'comparison.md').read_text() and not (tmp_path/'paired_episodes.csv').exists()
    with TestCase().assertRaisesRegex(ValueError,'missing verified pairs'): publish(tmp_path,m,final=True)


def test_paired_churn_does_not_treat_forced_targets_or_extra_follow_exposure_as_oscillation():
    a={'s/1':{'follow':100,'live_reversal':1,'SR':1},'t/1':{'follow':200,'live_reversal':2,'SR':1}}
    b={i:dict(r,follow=2*r['follow'],live_reversal=2*r['live_reversal'],forced_switch=100) for i,r in a.items()}
    assert rate_interval(a,b,'live_reversal',40)==[0.,0.]
    assert 'No clear increase' in paired_churn(a,b,{'delta_SR':0,'delta_SPL':0})['advice']
    for r in b.values(): r.update(SR=0,live_reversal=10)
    c=paired_churn(a,b,{'delta_SR':-1,'delta_SPL':-.1})
    assert c['rapid_live_delta_CI95_per100'][0]>0 and c['lost_with_candidate_live_reversal']==2
    assert 'separate switch-margin' in c['advice']
