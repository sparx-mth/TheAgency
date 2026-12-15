"""The locally designed partitions through the live policy and the replay, without Habitat, weights or a VLM.

The same paths ``test_paper_partition_runtime.py`` exercises for the ports:
a rule is chosen by one field of the policy file, its clusters reach the
anchored registry unmerged, each is a question with an id that stays, and a
replay reads the rule the run recorded.
"""
import json

import numpy as np
import pytest

from sparx_agency.core.planning.exploration.frontier_partitions import LOCAL
from sparx_agency.core.planning.exploration.frontier_partitions.openings import RULES
from sparx_agency.core.planning.object_search.frontier_views.settings import LifecycleSettings, ViewSettings
from sparx_agency.core.planning.object_search.frontier_views.tests.rig import Plan
from sparx_agency.core.planning.object_search.frontier_views.tests.test_live_search import VisualModel
from sparx_agency.core.planning.object_search.tests.fixtures import FakeDetector, frame, make_policy
from sparx_agency.tasks.planning.objnav_benchmark_runtime import frontier_view_replay as replay
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_frontier_view_replay import write_run


def live(name, monkeypatch, world):
    """A policy under partition ``name`` that maps ``world`` on every observation, and its visual model."""
    model = VisualModel([.5] * 8)
    policy, episode = make_policy(FakeDetector('bed'), model, frontier_lifecycle={'partition': name})
    update = policy.mapping.update

    def mapped(observation, **kwargs):
        update(observation, **kwargs)
        return world

    monkeypatch.setattr(policy.mapping, 'update', mapped)
    return policy, episode, model


@pytest.mark.parametrize('name, questions', [('opening_view', 2), ('opening_visit', 1), ('body_visit', 1)])
def test_a_live_boundary_is_as_many_stable_questions_as_frames_it_spans(name, questions, monkeypatch):
    # A room six metres by four with its whole east side unseen: four metres of straight boundary.
    world = Plan().wall(-1.1, -2.1, 5., 2.1).free(-1., -2., 5., 2.).world()
    policy, episode, model = live(name, monkeypatch, world)
    policy.plan(frame(episode, 0, depth=np.nan))
    nodes = policy.frontiers.nodes
    # 3.9 m between its end cells: two views, or one visit.
    assert len(nodes) == len(policy.frontiers.inventory.clusters) == questions
    assert RULES[name][0] == {2: 3.0, 1: 5.0}[questions]
    assert all(node.parts == 1 for node in nodes.values())       # no second merge in the registry
    assert sorted(node.size_cells for node in nodes.values()) == [40 // questions] * questions
    assert len(model.questions) > 0 and policy.frontiers.scores
    first = set(nodes)
    policy.plan(frame(episode, 1, depth=np.nan))
    assert set(policy.frontiers.nodes) == first


def test_the_two_flanks_of_a_shadow_are_one_live_question(monkeypatch):
    # The same room with a strip of unknown 0.3 m wide running in two metres from beyond its east wall: a
    # boundary down each flank. (Closed at both ends it would be a pocket nothing can stand in, which the sight
    # ledger settles before any rule sees it; a shadow is open to the unseen space at its far end.)
    plan = Plan().wall(-1.1, -2.1, 5.1, 2.1).free(-1., -2., 5., 2.).unknown(3., -0.2, 5.2, 0.1)

    def flanks(node, world):
        return {round(float(world.grid_to_world(int(col), int(row))[1]), 2) for row, col in zip(node.rows, node.cols)}

    for name in LOCAL:
        world = plan.world()
        policy, episode, _ = live(name, monkeypatch, world)
        policy.plan(frame(episode, 0, depth=np.nan))
        [node] = policy.frontiers.nodes.values()
        # One cluster from the rule itself: both flanks and the strip's end, 43 cells, nothing merged after.
        assert [cluster.size for cluster in policy.frontiers.inventory.clusters] == [43], name
        assert (node.size_cells, node.parts) == (43, 1) and {-0.25, 0.15} <= flanks(node, world)
    # The baseline cuts the same boundary by the side it faces and joins the two again within its 1.5 m: the
    # same 43 cells, reached in two steps and by a radius.
    world = plan.world()
    baseline, episode, _ = live('baseline', monkeypatch, world)
    baseline.plan(frame(episode, 0, depth=np.nan))
    [node] = baseline.frontiers.nodes.values()
    assert sorted(cluster.size for cluster in baseline.frontiers.inventory.clusters) == [21, 22]
    assert (node.size_cells, node.parts) == (43, 2)


@pytest.mark.parametrize('name', LOCAL)
def test_replay_reads_the_local_rule_a_run_recorded(name, tmp_path):
    recording, frames = write_run(tmp_path)
    options = {'variants': [replay.Variant('test', ViewSettings())]}
    config = {'frontier_search': {'lifecycle': {'mode': 'anchor', 'partition': name}}}
    (tmp_path / 'run.json').write_text(json.dumps({'config': {'method': config}}))
    recorded = replay.replay(recording, frames, **options)
    explicit = replay.replay(recording, frames, lifecycle=LifecycleSettings(partition=name), **options)
    assert recorded.steps == explicit.steps
    # Three boundaries metres apart, each under a view wide: every rule draws them as the baseline does.
    baseline = replay.replay(recording, frames, lifecycle=LifecycleSettings(), **options)
    assert [step['clusters'] for step in recorded.steps] == [step['clusters'] for step in baseline.steps]
    with pytest.raises(ValueError, match='legacy moving IDs'):
        LifecycleSettings(mode='legacy', partition=name)


