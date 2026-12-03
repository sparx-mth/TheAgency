from unittest import TestCase

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import soft_commitment_easy128 as easy
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.soft_commitment_easy128_report import decision


def point(i, x, d):
    return dict(episode_id=i, scene=i.split('/')[0], geodesic_m=d, spawn_x=x, spawn_y=0., spawn_z=0.)


def test_pick_is_by_navmesh_distance_then_id_and_deduplicates_before_quota():
    prior = {'h/old': (0., 0., 0.)}
    rows = [point('h/old', 100., .2), point('h/new-at-old', .009, .3), point('h/b', 1., 1.),
            point('h/a', 1., 1.), point('h/near-a', 1.005, 1.1), point('h/c', 3., 1.5), point('h/d', 8., 2.)]
    for data in (rows, list(reversed(rows))):
        assert [r['episode_id'] for r in easy.pick(data, prior, 2)] == ['h/a', 'h/c']
    with TestCase().assertRaisesRegex(ValueError, 'no padding'):
        easy.pick(rows, prior, 4)


def test_audit_uses_scene_local_coordinates_and_checks_both_sets():
    prior = {f'h{s}/hard{j}': (float(j), 0., 0.) for s in range(8) for j in range(16)}
    rows = [point(f'h{s}/easy{j}', 20.+j, 1.) for s in range(8) for j in range(16)]
    assert easy.audit(rows, prior, prior)['nearest_prior_spawn_m'] == 5.
    for replacement in (dict(rows[0], spawn_x=.009), dict(rows[0], spawn_x=21.005)):
        with TestCase().assertRaisesRegex(ValueError, 'overlapping spawn'):
            easy.audit([replacement, *rows[1:]], prior, prior)
    with TestCase().assertRaisesRegex(ValueError, 'IDs'):
        easy.audit([dict(rows[0], episode_id='h0/hard4'), *rows[1:]], prior, prior)


def test_cost_rule_requires_joint_minimum_and_respects_primary_evidence():
    row = {f'{a}_{k}': v for a, costs in zip(easy.trial.ARMS, [(10, 4), (5, 1), (7, 3)])
           for k, v in zip(('vlm_calls', 'mid_route'), costs)}
    null = dict(left='rigid', right='soft', holm_SR=1., holm_SPL=.8, delta_SR=.01, delta_SPL=.02)
    assert decision([row], [null])['winners'] == ['rigid']
    assert decision([dict(row, soft_vlm_calls=3)], [null])['winners'] == []
    assert decision([row], [dict(null, holm_SPL=.04)])['winners'] == ['soft']
