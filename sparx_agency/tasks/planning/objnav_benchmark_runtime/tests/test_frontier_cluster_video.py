from types import SimpleNamespace

import numpy as np
import pytest

from sparx_agency.core.planning.object_search.frontier_views.tests.test_live_search import two_gaps
from sparx_agency.core.planning.object_search.tests.fixtures import frame
from sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_cluster_geometry import frontier_cluster_geometry
from sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_cluster_panel import id_palette
from sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_cluster_video import _part_facings, decode_frame, merge_row
from sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_decision_trace import (
    FrontierDecisionTrace, held_frontier_goal, p_text, terminal_context)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_score_distribution import from_journals


def test_geometry_preserves_exact_live_cells_in_part_order(monkeypatch):
    p, episode, _ = two_gaps(monkeypatch, [.8, .2])
    p.plan(frame(episode, 0, depth=np.nan))
    result = frontier_cluster_geometry(p)
    assert len(result['nodes']) == 2
    for r in result['nodes']:
        n = p.frontiers.nodes[r['id']]
        rr, cc = np.unravel_index(r['cells'], result['shape'])
        assert np.array_equal(rr, n.rows) and np.array_equal(cc, n.cols)
        assert r['birth_step'] == 0 and sum(r['part_sizes']) == n.size_cells


def test_merge_directions_use_unknown_faces_and_do_not_claim_an_id_fusion():
    dark = np.zeros((8, 8), bool)
    dark[1:5, 2] = True
    dark[6, 3:7] = True
    first = np.arange(1, 5)*8 + 1
    second = 5*8 + np.arange(3, 7)
    _, dirs = _part_facings(np.r_[first, second], [4, 4], dark)
    assert dirs == ['E', 'N']
    n = dict(id=19, parts=2, cell_count=8, birth_step=3, part_sizes=[4,4], part_directions=dirs, probability=None)
    assert merge_row(3, n, {})['event'] == 'born_multipart'
    assert merge_row(5, n, {})['event'] == 'reappeared_multipart'
    event = merge_row(5, n, {19:1})
    assert event['event'] == '1_to_2_parts' and event['multidirectional'] and event['probability'] == 'pending'


def test_overlapping_live_id_colors_never_alias_and_missing_cells_are_not_reconstructed():
    active = [[1, 15, 29], [29, 44, 1], [1, 15, 29, 44]]
    colors = id_palette(active)
    assert all(len({colors[i] for i in ids}) == len(ids) for ids in active)
    with pytest.raises(ValueError, match='centroid-only'):
        decode_frame({'step': 0, 'method': {}}, SimpleNamespace())


def test_recorded_order_is_not_probability_sort_and_cached_frontier_is_not_always_motion_target():
    def node(i):
        bid = dict(step=0, frames=['a.jpg'], probability=.05)
        return str(i), dict(scored_step=0, history=[bid])
    solved = dict(order=[9,0], source='rpt_star', route_source='search', reason='', guarantee='optimal')
    fallback = dict(order=[0], source='fallback', route_source='', reason='TriangleInequalityError: bad arcs', guarantee='none')
    policy = dict(frontier_search=dict(nodes=dict([node(0),node(9)]), calls=2),
                  exploration_fallback={'stats':{}}, solver_records=[solved,fallback])
    trace = FrontierDecisionTrace(policy, 'vlm')

    def decision(t, order, serial, stored, selected):
        ids = [dict(id=i, probability=.05, score_revision=1, frames=['a.jpg']) for i in (0,9)]
        info = dict(kind='target_closing') if selected is None else dict(kind=f'frontier/{selected}', frontier_id=selected, probability=.05)
        row = dict(step=t, command=dict(info=info, waypoints=[[1,2]]), method=dict(state=info['kind'],
                   search=dict(frontier_nodes=ids, current=stored, order=order),
                   control_counters=dict(frontier_vlm=2, rpt=serial)))
        return trace.decision(row, ids), ids

    d, _ = decision(0, [], 0, None, None)
    assert d['solver_order'] == [] and d['answered'] == 2
    d, ns = decision(1, [9,0], 1, 0, 0)  # first solver proposal wasn't commanded
    assert d['selected_id'] == 0 and d['solver_order'] == [9,0] and d['new_solve']
    assert ns[0]['recorded_rank'] == 2 and ns[1]['recorded_rank'] == 1
    d, _ = decision(2, [0], 1, 0, None)
    assert d['selected_id'] is None and d['cached_id'] == 0 and not d['selected_path']
    assert d['solve_step'] == 1 and not d['new_solve'] and d['stored_order'] != d['solver_order']
    d, _ = decision(3, [0], 2, 0, 0)
    assert d['source'] == 'fallback' and d['selected_id'] == 0 and d['solve_step'] == 3
    assert terminal_context(d)['selected_id'] is None and not terminal_context(d)['new_solve']
    assert trace.finish()['histogram'] == [{'p':.05,'count':2}]


def test_distribution_counts_actual_revisions_not_frames_or_merged_copies(tmp_path):
    import json
    shard = tmp_path/'s'/'shard_001'
    shard.mkdir(parents=True)
    method = dict(llm_identity={'model':'test','digest':'pinned'}, pipeline_variant='rpt',
                  frontier_search={'lifecycle':{'mode':'upgrade'}})
    cfg = dict(method=method, selected_episode_ids=['s/1'], starts_validated=True, excluded_unreachable_episode_ids=[])
    pol = dict(frontier_search={'nodes':{'1':{'scored_step':0, 'history':[
        {'step':0, 'probability':.049}, {'step':1, 'probability':.05}]}}, 'calls':3}, exploration_fallback={'stats':{'frontier_vlm_failures':1}})
    row = dict(episode_id='s/1', agent_info={'policy':pol}, termination='stop', agent_error=None)
    for d in (shard,shard.parent):
        (d/'run.json').write_text(json.dumps({'config':cfg}))
        (d/'summary.json').write_text('{}')
        (d/'episodes.jsonl').write_text(json.dumps(row)+'\n')
    result = from_journals(tmp_path, 'test', ['s/1'])
    assert (result['responses'], result['failures'], result['percent_exactly_005']) == (2,1,50)
    assert result['quantiles']['50'] == pytest.approx(.0495)
    assert p_text(.049) != p_text(.05) and p_text(None) != p_text(0)
    with pytest.raises(ValueError, match='only 1/2'):
        from_journals(tmp_path, 'test', ['s/1','s/2'])


def test_absent_cluster_must_have_a_matching_unfinished_committed_leg():
    info = dict(frontier_id=7, frontier_goal=[1., 2.], probability=.3)
    search = dict(current=7, committed_goal=[1., 2.])
    record = dict(history=[dict(step=1, probability=.3)], retired_step=4)
    assert held_frontier_goal(info, search, {'7': record}, 3) == [1., 2.]
    for bad_info, step in ((dict(info, probability=.9), 3), (dict(info, frontier_goal=[2., 2.]), 3), (info, 4)):
        with pytest.raises(ValueError, match='no valid committed frontier'):
            held_frontier_goal(bad_info, search, {'7': record}, step)
