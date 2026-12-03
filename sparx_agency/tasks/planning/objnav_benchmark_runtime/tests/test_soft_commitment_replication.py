from unittest import TestCase

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import soft_commitment_replication as replication
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import soft_commitment_replication_report as report


def test_hard_selection_excludes_both_old_sets_before_ranking_and_never_pads():
    pool, levels, first, tuning = [], {}, [], []
    for s in range(8):
        for j in range(20):
            i = f'h{s}/{j:03}'
            levels[i] = dict(episode=i, category='lamp', start_kind='floor', start_level='0', goal_level='0',
                             goal_dz_m='0', path_max_rise_m='0', path_max_drop_m='0')
            pool.append(dict(episode=i, target='lamp', scene=f'h{s}', failures=1 if j < 17 else 0,
                             historical_median_spl=.35 if j == 17 else .9, difficulty=1-j/100, geodesic_m=4))
            if j < 8:
                first.append(i)
            if j == 8:
                tuning.append(i)
    rows = replication.select(pool, levels, first, tuning)
    assert [r['episode'] for r in rows] == [f'h{s}/{j:03}' for s in range(8) for j in range(9, 17)]
    assert replication.select(list(reversed(pool)), levels, first, tuning) == rows
    fewer = [r for r in pool if r['episode'] not in ('h0/015', 'h0/016')]
    with TestCase().assertRaisesRegex(ValueError, 'not enough qualifying episodes'):
        replication.select(fewer, levels, first, tuning)
    levels['h0/010']['goal_level'] = '1'
    with TestCase().assertRaisesRegex(ValueError, 'path, scene or target'):
        replication.select(pool, levels, first, tuning)


def test_pooling_rejects_repeated_identity_even_across_cohorts():
    first = [dict(episode_id=f'h/{i}') for i in range(64)]
    new = [dict(episode_id=f'h/{64+i}') for i in range(64)]
    assert len(report.join(first, new)) == 128
    with TestCase().assertRaisesRegex(ValueError, 'non-overlapping'):
        report.join(first, [first[0], *new[1:]])
    with TestCase().assertRaisesRegex(ValueError, 'complete'):
        report.join(first[:-1], new)


def test_paired_statistics_have_expected_direction_exact_p_and_holm_family():
    rows = []
    for i in range(8):
        row: dict = dict(episode_id=f'h/{i}', cohort='new', target='lamp')
        for name in replication.trial.ARMS:
            sr = int(name == 'rigid')
            for k, v in dict(SR=sr, SPL=float(sr), steps=100, vlm_calls=10, mid_route=2, vlm_failures=0,
                             termination='stop').items():
                row[name+'_'+k] = v
        rows.append(row)
    br, bs, rs = report.comparisons(rows)
    assert (br['wins'], br['losses'], br['delta_SR'], br['delta_SPL']) == (8, 0, 1, 1)
    assert br['p_SR'] == br['p_SPL'] == 2/256
    assert br['holm_SR'] == br['holm_SPL'] == 6*2/256
    assert bs['p_SR'] == bs['p_SPL'] == bs['holm_SR'] == 1
    assert rs['delta_SR'] == rs['delta_SPL'] == -1 and rs['p_SR'] == br['p_SR']

