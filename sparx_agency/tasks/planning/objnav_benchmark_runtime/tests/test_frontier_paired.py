from collections import Counter
import csv
import json
from unittest import TestCase

import numpy as np

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_paired import (
    DEFAULT_LEVELS, HARD_SURVEY, check_frontier_responses, hard_selection, read_levels, selection)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_paired_report import concordance, describe, episode_stats, paired


def test_frozen_sample_balances_scenes_independently_of_order_or_results():
    rows = read_levels(DEFAULT_LEVELS)
    ids = selection(rows)
    assert ids == selection(reversed(rows)) and len(ids) == len(set(ids)) == 64
    assert set(Counter(i.split('/')[0] for i in ids).values()) == {8}
    assert min(float(r['geodesic_m']) for r in rows if r['episode'] in ids) >= 3


def test_three_view_holdout_is_scene_balanced_and_each_id_has_historical_failure_or_low_spl():
    ids = hard_selection()
    with HARD_SURVEY.open(newline='') as stream:
        rows = {r['episode']: r for r in csv.DictReader(stream)}
    assert len(set(ids)) == len(ids) == 64
    assert sorted(Counter(rows[i]['scene'] for i in ids).values()) == [8] * 8
    assert all(int(rows[i]['failures']) or float(rows[i]['historical_median_spl']) <= .35 for i in ids)


def test_fallback_only_outage_cannot_enter_the_paired_comparison(tmp_path):
    journal = tmp_path/'episodes.jsonl'
    def row(calls, failures):
        return json.dumps(dict(episode_id='s/1', agent_info={'policy': {
            'frontier_search': {'calls': calls}, 'exploration_fallback': {'stats': {'frontier_vlm_failures': failures}}}}))
    journal.write_text(row(0, 0) + '\n' + row(5, 1) + '\n')
    check_frontier_responses(journal)
    journal.write_text(row(5, 5))
    with TestCase().assertRaisesRegex(RuntimeError, 'all 5 VLM requests failed'):
        check_frontier_responses(journal)


def test_ties_and_counterfactual_score_updates_have_consistent_denominators():
    assert concordance([(.1, -.5), (.7, .9)]) == (1, 1)
    assert concordance([(.7, -.5), (.7, .9)]) == (.5, 1)
    assert concordance([(.1, .9), (.7, .9)]) == (0, 0)
    record = dict(episode_id='s/1', steps=2, success=True, spl=.7, agent_error=None, target_category='chair',
                  stop_called=True, distance_to_goal_m=0, agent_info={'policy': {
                      'frontier_search': {'calls': 3, 'nodes': {'1': {'scored_step': 0}, '2': {'scored_step': 0}}},
                      'exploration_fallback': {'stats': {}}}})
    def step(t, x):
        return {'step': t, 'pose': {'x': 0, 'y': 0, 'z': .2}, 'command': {'info': {'frontier_id': 1}},
                'method': {'search': {'frontier_nodes': [dict(id=1, xy=(x, 0), probability=.6, state='scored'),
                                                         dict(id=2, xy=(-1, 0), probability=.2, state='scored')]}}}
    out = describe([episode_stats(record, [step(0, 1), step(1, 3)], lambda *args: np.array([1., 0.]))])
    assert out['drift_share'] == .5 and out['direction_concordance'] == 1 and out['calls_per_100'] == 150
    old = dict(step=0, quality=.1, through=.02, probability=.6, frames=['step_000000.jpg'], poses=[[0, 0, 0, 0, 0]])
    new = dict(step=1, quality=.45, through=.32, probability=.01, frames=['step_000001.jpg'], poses=[[.5, 0, 0, 0, 0]])
    record['agent_info']['policy']['frontier_search']['nodes']['1']['history'] = [old, new]
    trace = [step(0, 1), step(1, 1)]
    for j, t in enumerate(trace):
        t['method']['search']['frontier_nodes'][0].update(anchor_xy=(1, 0), extracted_seed_cell=(10 + 20*j, 0),
            frame_floor=0, frames=[old, new][j]['frames'], probability=[old, new][j]['probability'])
    changed = episode_stats(record, trace, lambda *args: np.array([1., 0.]))
    assert changed['drift'] == 0 and changed['extracted_drift'] == 1
    assert changed['matched_updates'] == 1 and changed['matched_update_gain'] == -1
    a = {'s/1': dict(target='chair', SR=1, SPL=.6), 's/2': dict(target='bed', SR=0, SPL=0)}
    assert paired(a, a)['CI95_SPL'] == [0, 0]
    with TestCase().assertRaisesRegex(ValueError, 'identical'):
        paired(a, {'s/1': a['s/1']})



