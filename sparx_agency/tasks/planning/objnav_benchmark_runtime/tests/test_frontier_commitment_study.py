from types import SimpleNamespace

import pytest

from sparx_agency.core.planning.objnav.types.command import NavigationCommand
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_commitment_study import MotionAudit, check_arm, summarize


def test_audit_counts_unfinished_solves_not_blockage_repairs_or_owned_steps():
    policy = SimpleNamespace(name='rpt', solver=SimpleNamespace(calls=0), mapping=SimpleNamespace(floor_id=0),
                             route_memory=SimpleNamespace(stats={}), last_world=SimpleNamespace(resolution=.1),
                             frontiers=SimpleNamespace(ledger=SimpleNamespace(nodes={
                                 7: SimpleNamespace(visited_step=None, retired_step=None)})),
                             converter_params=SimpleNamespace(goal_tolerance_m=.2), _action_owner='search',
                             reset=lambda *_: None, episode_info=lambda: {})
    follow = NavigationCommand.follow([(0, 0), (3, 0)], info={'frontier_id': 7})
    commands = [follow, follow, follow] + [NavigationCommand.hold(info={'kind': owner})
                                          for owner in ('warmup', 'target_closing', 'fallback_hold')]

    def scripted(obs):
        if obs.step < 3:
            policy.solver.calls += 1
        return commands[obs.step]

    policy.plan = scripted
    audit = MotionAudit(policy)
    audit.reset(None, None)
    for step, command in enumerate(commands):
        obs = SimpleNamespace(step=step, pose=SimpleNamespace(x=0, y=0))
        if step == 2:
            audit.notify_blocked(obs)
        assert audit.plan(obs) is command
    assert audit.episode_info()['route_audit'] == {'mid_route': 1, 'no_target': 1}


def test_comparison_never_publishes_partial_duplicate_or_fallback_only_rows():
    ids = ['scene/%d' % i for i in range(64)]
    policy = dict(frontier_search={'calls': 3}, exploration_fallback={'stats': {}},
                  route_audit={'mid_route': 1, 'no_target': 2})
    rows = [dict(episode_id=i, agent_error=None, termination='stop', success=True, spl=.25,
                 steps=10, agent_info={'policy': policy}) for i in ids]
    assert summarize(rows, ids) == (1., .25, 10., 192, 64, 128)
    for bad in (rows[:-1], [rows[0]] + rows[:-1]):
        with pytest.raises(ValueError, match='64 distinct starts'):
            summarize(bad, ids)
    policy['exploration_fallback']['stats']['frontier_vlm_failures'] = 3
    with pytest.raises(ValueError, match='fallback-only'):
        summarize(rows, ids)


def test_ideal_gt_requires_both_reference_sensors_without_enabling_gt_for_service_runs():
    gt = dict(detector={'metadata': {'backend': 'ground_truth'}}, segmenter={'metadata': {'backend': 'ground_truth'}},
              ground_truth={'min_pixels': 64}, segmentation={'enabled': True})
    spec = dict(ids=['s/1'], llm={'model': 'vlm'}, admission={'model': {'digest': 'pinned'}}, ideal_gt=gt)
    method = dict(gt, pipeline_variant='rpt', frontier_search={'lifecycle': {'mode': 'anchor'}},
                  llm=spec['llm'], llm_identity={'digest': 'pinned'}, perception='ground-truth',
                  ground_truth_semantics=True, ground_truth_stairs=False)
    cfg = dict(method=method, selected_episode_ids=['s/1'], seed=17, starts_validated=True,
               excluded_unreachable_episode_ids=[], perception='ground-truth', recording={'enabled': False})
    check_arm(cfg, spec)
    for changed in (dict(segmentation={'enabled': False}), dict(ground_truth_stairs=True),
                    dict(segmenter={'metadata': {'backend': 'service'}})):
        with pytest.raises(ValueError, match='Ideal'):
            check_arm(dict(cfg, method=dict(method, **changed)), spec)
    with pytest.raises(ValueError, match='service detector'):
        check_arm(cfg, dict(spec, ideal_gt=None))
