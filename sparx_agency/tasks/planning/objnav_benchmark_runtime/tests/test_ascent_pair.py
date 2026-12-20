from copy import deepcopy
import fcntl
import json

import pytest

from sparx_agency.core.mapping.detection.ascent_releases import RELEASES
from sparx_agency.tasks.mapping.scene_graph.serve.contract import ASCENT_JPEG
from sparx_agency.tasks.planning.objnav_benchmark.records import ACTION_NAMES
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_box_probe import TARGETS, compare
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair import command, require_idle_reference, run
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import ARMS, publish, save
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_diagnostics import recording


IDS = ['room/%06d' % n for n in range(4)]


def config(plan, arm) -> dict:
    closing = {'method': 'legacy' if arm == ARMS[0] else 'ascent'}
    return dict(source_sha256='src', selected_episode_ids=IDS, seed=17, starts_validated=True,
                excluded_unreachable_episode_ids=[], protocol=plan['protocol'], evaluation={},
                dataset={'files': [{'path': k, 'sha256': v} for k, v in plan['files'].items()]},
                recording={'enabled': True, 'video': False}, navmesh_by_scene={'room': {}},
                agent_converter={}, runtime={}, renderer='test', kinematics={},
                method=dict(target_closing=dict(closing), adaptation={'target_closing': dict(closing), 'multifloor': {}},
                            detector={'metadata': {'backend': 'ascent', 'preprocessing': {}, 'components': {
                                k: {'checkpoint_sha256': v.sha256} for k, v in RELEASES.items()}}},
                            segmenter={'metadata': {'checkpoint_sha256': 'sam'}}, segmentation={'enabled': True},
                            ground_truth_semantics=False, llm_identity={'digest': 'vlm'},
                            llm={'model': 'test', 'num_ctx': 8192, 'seed': 17, 'temperature': 0},
                            allow_stair_traversal=False, pipeline_variant='rpt'))


def row(n, ok, target_stop, steps, error=False):
    actions = dict.fromkeys(ACTION_NAMES, 0)
    actions.update(STOP=1, TURN_LEFT=steps-1)
    return dict(schema='objnav_episode/1', agent='test', episode_id=IDS[n], scene_id='room', target_category='chair',
                benchmark='mp3d_v1', split='val', success=ok, spl=.5 if ok else 0., soft_spl=0., stop_called=True,
                distance_to_goal_m=0. if ok else 2., path_length_m=1., observed_path_length_m=1., shortest_path_m=1.,
                start_distance_to_goal_m=1., steps=steps, termination='agent_error' if error else 'stop',
                agent_error='offline fake' if error else None, wall_s=.1, action_counts=actions,
                agent_info={'policy': {'target_closing': {'active': target_stop, 'phase': 'STOP' if target_stop else 'SEARCH'}}})


def trial(root):
    plan = dict(ids=IDS, cohort=IDS[:2], original={i: dict(target='chair', success=n >= 2, spl=.5 if n >= 2 else 0,
                steps=50, wrong_stop=False) for n, i in enumerate(IDS)},
                historical_698={}, selection='test', source_sha256='src', protocol={'max_steps': 500}, picture_retry=None,
                evaluation={}, model='test', model_digest='vlm', mask_sha256='sam', multifloor={}, stairs=False, seed=17,
                files={n: n for n in ('val.json.gz','room.json.gz','room.glb','room.navmesh')})
    save(root/'trial.json', plan); save(root/'episode_ids.json', IDS)
    for arm in ARMS:
        path = root/arm/'room'
        path.mkdir(parents=True)
        save(path/'run.json', {'config': config(plan, arm)})
        for i in IDS:
            rec = recording(path, i)
            rec.mkdir(parents=True)
            save(rec/'episode.json', dict(episode_id=i, scene='room', target='chair'))
            (rec/'trajectory.csv').write_text('step,x,y,z,yaw,camera_pitch\n0,1,2,3,0,0\n')
    return plan


def journal(root, arm, rows):
    (root/arm/'room/episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))


def test_paired_score_counts_only_measured_ids_and_target_stops(tmp_path):
    trial(tmp_path)
    assert publish(tmp_path)['ascent_vs_legacy']['net'] is None
    journal(tmp_path, ARMS[0], [row(0,False,True,60),row(1,False,True,40),row(2,True,True,20),row(3,True,True,20)])
    journal(tmp_path, ARMS[1], [row(0,True,True,11),row(1,False,False,25),row(2,False,True,31)])
    result = publish(tmp_path)
    pair = result['ascent_vs_legacy']
    assert (pair['gained_ids'], pair['lost_ids'], pair['net']) == ([IDS[0]], [IDS[2]], 0)
    assert pair['after'] == {'n':3, 'SR':1/3, 'SPL':.5/3, 'target_stops_outside_zone':1, 'mean_steps':67/3,'total_steps':67}
    assert result['arms']['ascent']['pending_ids'] == [IDS[3]]
    assert (tmp_path/'share/ascent_failed_698_ids.txt').read_text() == IDS[1]+'\n'
    journal(tmp_path, ARMS[1], [row(0,True,True,11),row(1,False,False,25),row(2,False,True,31),row(3,False,False,5,True)])
    result = publish(tmp_path)
    assert result['arms']['ascent']['error_ids'] == [IDS[3]] and result['ascent_vs_legacy']['matched'] == 3


@pytest.mark.parametrize('bad', ['id','source','seed','content','mask','vlm','stairs','converter','retry'])
def test_drift_is_an_error_not_an_improvement(tmp_path, bad):
    plan = trial(tmp_path)
    cfg = config(plan, 'ascent')
    if bad == 'id': cfg['selected_episode_ids'] = IDS[::-1]
    if bad == 'source': cfg['source_sha256'] = 'another'
    if bad == 'seed': cfg['seed'] += 1
    if bad == 'content': cfg['dataset']['files'][1]['sha256'] = 'different start pose file'
    if bad == 'mask': cfg['method']['segmenter']['metadata']['checkpoint_sha256'] = 'other'
    if bad == 'vlm': cfg['method']['llm_identity']['digest'] = 'other'
    if bad == 'stairs': cfg['method']['allow_stair_traversal'] = True
    if bad == 'converter': cfg['agent_converter']['heading_hysteresis_deg'] = 1.
    if bad == 'retry': cfg['method']['detector']['metadata']['preprocessing']['picture_retry'] = 'localized'
    save(tmp_path/'ascent/room/run.json', {'config':cfg})
    with pytest.raises(ValueError):
        publish(tmp_path)


def test_wrong_or_duplicate_row_refused_and_no_implicit_launch(tmp_path):
    trial(tmp_path)
    journal(tmp_path, ARMS[0], [row(0,True,True,11)]*2)
    with pytest.raises(ValueError, match='duplicate'):
        publish(tmp_path)
    with pytest.raises(ValueError, match='resources are reserved'):
        run(tmp_path, False)
    commands = [command(tmp_path, tmp_path, arm) for arm in ARMS]
    assert [c[c.index('--episode-ids-file')+1] for c in commands] == [str(tmp_path/'episode_ids.json')]*2


def test_identical_ids_but_different_executed_heading_are_not_matched(tmp_path):
    trial(tmp_path)
    for arm in ARMS:
        journal(tmp_path, arm, [row(0,True,True,20)])
    (recording(tmp_path/'ascent/room', IDS[0])/'trajectory.csv').write_text('step,x,y,z,yaw,camera_pitch\n0,1,2,3,1,0\n')
    with pytest.raises(ValueError, match='pose mismatch'):
        publish(tmp_path)


def test_paired_arm_refuses_busy_reference(tmp_path):
    path = tmp_path/'run.lock'
    with path.open('w') as active:
        fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match='still running'):
            require_idle_reference(path)
    require_idle_reference(path)


def test_fixed_view_probe_does_not_cancel_a_new_distractor_with_a_positive():
    box = [1,1,6,6]
    before = {'index_sha256':'test', 'detector':{'metadata':{'wire':ASCENT_JPEG, 'preprocessing':{}, 'detector_config':{},
              'components':{k:{'checkpoint_sha256':r.sha256} for k,r in RELEASES.items()}}}, 'frames':{}}
    for label in TARGETS:
        before['frames'][label] = dict(truth=label, refs=[box], sha256=label,
                                       queries={q:dict(wire=label, boxes=[], scores=[]) for q in TARGETS})
    after = deepcopy(before)
    after['detector']['metadata']['preprocessing']['picture_retry'] = 'localized'
    with pytest.raises(ValueError, match='without picture retry'):
        compare(before, after)
    after['detector']['metadata']['preprocessing'].clear()
    for label in ('picture', 'shower'):
        after['frames'][label]['queries']['picture'].update(boxes=[box], scores=[.4])
    result = compare(before, after)
    assert result['after']['picture_matched_views'] == result['after']['picture_distractor_claims'] == 1
    assert not result['passes_negative_gate'] and result['new_distractor_claims'][0]['annotated'] == 'shower'
    after['frames']['shower']['queries']['picture']['wire'] = 'another frame'
    with pytest.raises(ValueError, match='submitted RGB'):
        compare(before, after)


