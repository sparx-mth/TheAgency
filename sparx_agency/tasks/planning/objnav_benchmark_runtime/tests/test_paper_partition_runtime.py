"""Exercise the shared live and recorded ObjectNav paths without Habitat, weights or a VLM."""
import json

import numpy as np
import pytest

from sparx_agency.core.planning.exploration.frontier_partitions import PARTITIONS
from sparx_agency.core.planning.object_search.frontier_views.settings import LifecycleSettings, ViewSettings
from sparx_agency.core.planning.object_search.frontier_views.tests.rig import Plan
from sparx_agency.core.planning.object_search.frontier_views.tests.test_live_search import VisualModel
from sparx_agency.core.planning.object_search.tests.fixtures import FakeDetector, frame, make_policy
from sparx_agency.tasks.planning.objnav_benchmark_runtime import frontier_view_replay as replay
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_frontier_view_replay import write_run
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_ground_truth_vlm_policy import perceive


@pytest.mark.parametrize('dataset', ['hm3d', 'mp3d'])
def test_policy_config_changes_only_membership(dataset, monkeypatch, tmp_path):
    profile = tmp_path / 'partition.json'
    _, default = perceive(dataset, monkeypatch)
    for name in PARTITIONS:
        profile.write_text(json.dumps({'frontier_lifecycle': {'partition': name}}))
        policy, config = perceive(dataset, monkeypatch, policy_config=profile)
        assert policy.settings.frontier_lifecycle.partition == name
        for owner in (config['frontier_search']['lifecycle'], config['adaptation']['frontier_lifecycle']):
            if name == 'baseline':
                assert 'partition' not in owner  # pre-existing exact-config locks remain valid
            else:
                assert owner.pop('partition') == name
        assert config == default


def test_invalid_or_incompatible_partition_is_not_silently_substituted():
    with pytest.raises(ValueError, match='unknown frontier partition'):
        LifecycleSettings(partition='made-up')
    with pytest.raises(ValueError, match='legacy moving IDs'):
        LifecycleSettings(mode='legacy', partition='apexnav_pca')


def test_live_pca_siblings_are_distinct_stable_questions(monkeypatch):
    model = VisualModel([.5] * 4)
    policy, ep = make_policy(FakeDetector('bed'), model, frontier_lifecycle={'partition': 'apexnav_pca'})
    world = Plan().wall(-1.1, -2.1, 5., 2.1).free(-1., -2., 5., 2.).world()
    update = policy.mapping.update

    def mapped(observation, **kwargs):
        update(observation, **kwargs)
        return world

    monkeypatch.setattr(policy.mapping, 'update', mapped)
    policy.plan(frame(ep, 0, depth=np.nan))
    nodes = policy.frontiers.nodes
    assert len(nodes) == len(policy.frontiers.inventory.clusters) == 4
    assert all(n.parts == 1 for n in nodes.values())
    assert len(model.questions) > 0 and policy.frontiers.scores
    first = set(nodes)
    policy.plan(frame(ep, 1, depth=np.nan))
    assert set(policy.frontiers.nodes) == first


def test_replay_honours_the_recorded_membership_without_an_override(tmp_path):
    recording, frames = write_run(tmp_path)
    opts = {'variants': [replay.Variant('test', ViewSettings())]}
    baseline = replay.replay(recording, frames, lifecycle=LifecycleSettings(), **opts)
    config = {'frontier_search': {'lifecycle': {'mode': 'anchor', 'partition': 'apexnav_pca'}}}
    (tmp_path / 'run.json').write_text(json.dumps({'config': {'method': config}}))
    paper = replay.replay(recording, frames, **opts)
    explicit = replay.replay(recording, frames, lifecycle=LifecycleSettings(partition='apexnav_pca'), **opts)
    assert paper.steps == explicit.steps
    assert paper.steps[0]['clusters'] > baseline.steps[0]['clusters']
    assert len(paper.steps[0]['nodes']) == paper.steps[0]['clusters']
