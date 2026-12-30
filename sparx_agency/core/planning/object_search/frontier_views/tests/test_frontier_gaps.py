"""Geometry from e58dfe53 and the current visual RPT path from extraction to fallback."""
from dataclasses import replace
import json

import numpy as np
import pytest

from sparx_agency.core.planning.object_search.exploration.frontier_gaps import probe_gap, required_depth_m
from sparx_agency.core.planning.object_search.frontier_views.settings import LifecycleSettings
from sparx_agency.core.planning.object_search.frontier_views.tests.rig import Plan, VALUES
from sparx_agency.core.planning.object_search.tests.fixtures import FakeDetector, frame, make_policy
from sparx_agency.core.planning.object_search.world_model.sightlines import SightLedger
from sparx_agency.core.planning.objnav.labels.datasets.mp3d import mp3d_label_mapper


@pytest.mark.parametrize('depth,width,is_gap', [(.4, 2.8, True), (2., .4, True),
                                                 (3., .5, False), (3., 2., False), (1.4, 2., False)])
def test_depth_width_and_deep_ray_veto(depth, width, is_gap):
    # Centre the thin, deep corridor on a cell: the veto is a ray reaching
    # the limit, not an inference from the corridor's true length.
    mid = .05 if width == .5 else 0.
    world = Plan().free(-5, -5, 5, 5).unknown(0, mid - width / 2, depth, mid + width / 2).world()
    probe = probe_gap(world, world.world_to_grid(-.05, .05))
    assert probe.is_gap(.7) == is_gap
    assert (probe.deep_rays > 0) == (depth >= 2.5)
    assert all(world.grid[y, x] == VALUES.unknown for x, y in probe.cells)


def test_target_scale_and_no_unknown():
    labels = mp3d_label_mapper().target_labels
    assert required_depth_m(labels('chair')) == required_depth_m(labels('picture')) == .7
    assert required_depth_m(labels('sofa')) == .8
    assert required_depth_m(labels('bed')) == .9
    world = Plan().free(-5, -5, 5, 5).unknown(0, -.75, .8, .75).world()
    probe = probe_gap(world, world.world_to_grid(-.05, .05))
    assert probe.is_gap(required_depth_m(labels('bed')))
    assert not probe.is_gap(required_depth_m(labels('chair')))
    assert probe_gap(world, world.world_to_grid(-2, 0)) is None


def test_gap_marks_are_floor_local_invalidate_cache_and_never_overwrite_measurements():
    sight = SightLedger(None)
    plan = Plan().free(-1, -1, 0, 1)
    world = plan.world()
    cell = world.world_to_grid(.05, .05)
    x, y = cell
    assert sight.overlay(world, step=2).grid[y, x] == VALUES.unknown
    assert sight.settle_gaps(world, {cell, (x - 1, y)}) == 1
    assert sight.settle_gaps(world, {cell}) == 0
    assert sight.overlay(world, step=2).grid[y, x] == VALUES.occupied
    assert sight.overlay(world, floor_id=1, step=2).grid[y, x] == VALUES.unknown
    assert world.grid[y, x] == VALUES.unknown
    seen = plan.free(0, -1, 1, 1).world()
    assert sight.overlay(seen, step=3).grid[y, x] == sight.gap_overlay(seen).grid[y, x] == VALUES.free


@pytest.mark.parametrize('invalid', ['"false"', '1', 'null'])
def test_default_off_and_strict_switch(invalid):
    assert LifecycleSettings().micro_frontier_pruning is False
    with pytest.raises(ValueError, match='micro_frontier_pruning'):
        LifecycleSettings(micro_frontier_pruning=json.loads(invalid))


@pytest.mark.parametrize('enabled', [False, True])
def test_visual_candidates_and_fallback_share_the_same_probe(enabled):
    policy, ep = make_policy(FakeDetector('bed'), frontier_lifecycle={'micro_frontier_pruning': enabled})
    # Two visible edges. The upper one has a back wall; the lower runs into unmapped space.
    # Disable only the pre-existing pocket heuristic so the two mechanisms can be tested separately.
    policy.sight.settings = replace(policy.sight.settings, pocket_max_m2=.001)
    world = (Plan().wall(-2, -3, 6, 3).free(-1, -2.5, 4, 2.5)
             .unknown(4, .8, 4.4, 1.8).unknown(4, -1.8, 10, -.8).world())
    obs = frame(ep, 0, depth=np.nan)
    policy.last_observed_world = world
    policy.sight.observe(obs, world)
    policy.frame_log.add(obs)
    search = policy.frontiers
    search.refresh(obs, world, on_floor=True)
    goals = search.inventory.goals
    assert len(goals) == 2
    exits, demoted = policy.fallback._exits(world, goals, obs)
    assert len(demoted) == int(enabled) and len(exits) == 2 - int(enabled)
    assert len(search.nodes) == len(exits)
    search.score(obs, world)
    assert search.calls == len(exits)
    if enabled:
        assert demoted[0].xy[1] > 0 > exits[0].xy[1]
        assert policy.frontier_gaps.stats['gaps'] == 1
        assert policy.frontier_gaps.stats['cells_settled'] > 0
        assert policy.fallback._frontier_world(world) is not world
        search.refresh(frame(ep, 1), world, on_floor=False)
        assert not search.gaps
        policy.reset(ep, policy.target)
        assert policy.frontier_gaps.stats['gaps'] == 0
    else:
        assert policy.frontier_gaps is None and policy.fallback._frontier_world(world) is world
