"""The paired report must compare the switch, not a different policy or a subset of survivors."""
import csv
import json

import pytest

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import micro_frontier_ab as ab


def config(enabled):
    def policy():
        return dict(adaptation=dict(frontier_lifecycle={ab.FLAG: enabled}),
                    frontier_search=dict(lifecycle={ab.FLAG: enabled, 'commitment': 'rigid'}))

    method = dict(**policy(), perception='ground-truth', segmentation={'enabled': True},
                  detector={'metadata': {'backend': 'ground_truth'}}, segmenter={'metadata': {'backend': 'ground_truth'}},
                  ground_truth_semantics=True, ground_truth_stairs=False, pipeline_variant='rpt',
                  llm_identity=dict(model=ab.MODEL, digest='weights'), llm=dict(seed=17, temperature=0))
    return dict(selected_episode_ids=['a'], episode_ids=['a'], seed=17, source_sha256='source', starts_validated=True,
                excluded_unreachable_episode_ids=[], split='val', renderer='software', recording=dict(enabled=True, video=False),
                perception='ground-truth', method=method, policy=policy())


def test_only_the_verified_switch_is_exempt_from_policy_equality():
    args = (['a'], 'source', 'weights')
    off, on = config(False), config(True)
    control = ab.controls(off, 'off', *args)
    assert ab.controls(on, 'on', *args) == control
    on['method']['frontier_search']['lifecycle']['commitment'] = 'softened'
    assert ab.controls(on, 'on', *args) != control
    with pytest.raises(ValueError, match='pruning setting'):
        ab.controls(off, 'on', *args)
    on['method']['segmentation']['enabled'] = False
    with pytest.raises(ValueError, match='GT boxes and masks'):
        ab.controls(on, 'on', *args)


def example():
    ids = [f'test/{j}' for j in range(ab.COUNT)]
    plan = dict(episode_ids=ids, starts={i: {'target': 'bed'} for i in ids}, source_sha256='source')
    row = dict(success=False, stop_called=False, spl=0., soft_spl=0., steps=500, start_m=5., distance_to_goal_m=4.,
               path_m=12., nodes=3, calls=3, failed_calls=0, fallback_failures=0, probed=0, gaps=0, cells_settled=0,
               start=[0.] * 5)
    rows = {'off': {i: dict(row) for i in ids}, 'on': {i: dict(row, calls=2, probed=2, gaps=1) for i in ids}}
    rows['on'][ids[0]].update(success=True, stop_called=True, steps=100, spl=.4, distance_to_goal_m=.03)
    return plan, rows


def test_report_uses_all_episodes_and_counts_actual_calls(tmp_path):
    plan, rows = example()
    ab.publish(tmp_path, plan, rows)
    report = json.loads((tmp_path/'comparison.json').read_text())
    assert report['paired']['to_success'] == ['test/0'] and not report['paired']['to_failure']
    assert report['arms']['on']['sr'] == .02 and report['arms']['on']['spl'] == pytest.approx(.4/50)
    assert report['arms']['on']['calls'] == 100 and report['arms']['off']['calls'] == 150
    with (tmp_path/'episodes.csv').open() as stream:
        assert len(list(csv.DictReader(stream))) == 50


@pytest.mark.parametrize('problem', ['pose', 'missing', 'no_probe', 'no_vlm'])
def test_invalid_pair_is_not_published(tmp_path, problem):
    plan, rows = example()
    if problem == 'pose':
        rows['on']['test/1']['start'] = [0, 0, 0, .2, 0]
    elif problem == 'missing':
        rows['off'].pop('test/2')
    else:
        for row in rows['on'].values():
            row['probed' if problem == 'no_probe' else 'calls'] = 0
    with pytest.raises(ValueError):
        ab.publish(tmp_path, plan, rows)
    assert not (tmp_path/'comparison.md').exists()
