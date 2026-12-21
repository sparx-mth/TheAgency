"""Hand-counted floor unions and real search-boundary regressions."""
from dataclasses import replace
import math

import numpy as np
import pytest

from sparx_agency.core.planning.object_search.frontier_views.tests.rig import Plan, room_with_doorway
from sparx_agency.core.planning.object_search.frontier_views.tests.test_live_search import two_gaps
from sparx_agency.core.planning.object_search.multifloor.floor_potential import (
    FloorExplorationEstimator, diversity, fresh_gain)
from sparx_agency.core.planning.object_search.multifloor.floor_progress import FloorProgress
from sparx_agency.core.planning.object_search.multifloor.records import (
    EpisodeState, FloorState, FrontierBid, Opportunity, PlanningSnapshot)
from sparx_agency.core.planning.object_search.multifloor.snapshot import capture
from sparx_agency.core.planning.object_search.tests.fixtures import frame, make_policy


def test_real_order_boundary_is_read_only(monkeypatch):
    p, ep, model = two_gaps(monkeypatch, [.1, .9])
    snapshots = []

    def review(obs, world, trigger):
        assert p.frontiers.current is None and trigger == "head"
        snapshots.append(capture(p, obs, world, 0, squeeze=True))

    p.frontiers.review = review
    command = p.plan(frame(ep, 0, np.nan))
    snap, = snapshots
    assert snap.valid and snap.ordered_ids == p.solver.last.order
    assert snap.ordered_ids[0] == command.info["frontier_id"]
    assert [b.raw_p for b in snap.bids if b.source == "visual"] == [.1, .9]
    progress = FloorProgress(EpisodeState(500), FloorState(0, 0))
    progress.observe(snap, True)
    result = FloorExplorationEstimator().estimate(snap, progress)
    assert result.group_count == 2 and result.size_interval[0] == result.mapped_m2
    assert len(model.questions) == 2 and p.solver.calls == 1 and snap.ordered_ids == tuple(p.frontiers.order)
    for mask in (snap.guarded_world.grid, snap.observed, snap.resolved, snap.distance_m):
        with pytest.raises(ValueError):
            mask[0, 0] = 0
    assert not capture(p, frame(ep, 1), p.last_world, 0).valid


def test_unique_assignment_scenarios_and_attempt_learning():
    w = Plan().free(-5, -2, 5, 2).world()
    seen = w.grid == w.values.free
    seen[110:] = False
    bids = tuple(FrontierBid(0, i, (100, 100), (0., 0.), (0., 0.), frozenset(), d_m=3.) for i in range(2))
    snap = PlanningSnapshot(0, 0, 1, 0, (0., 0.), 0., w, w, ~seen, seen, np.zeros_like(seen, float), 0,
                            bids, (0, 1))
    progress = FloorProgress(EpisodeState(500, conversions=[.5] * 3, continuations=[0.] * 3), FloorState(0, 0))
    progress.observe(snap, True)
    groups = tuple(Opportunity(i, (b.key,), b.xy, 0., i, frozenset(r), frozenset(),
                               representative=b.key, birth_faces=frozenset((i,)))
                   for i, (b, r) in enumerate(zip(bids, (range(1800), range(500, 2100)))))
    estimator = FloorExplorationEstimator()
    result = estimator.attribute(snap, progress, groups)
    assert (result.mapped_m2, result.inspected_m2, result.unknown_m2, result.size_m2,
            result.remaining_m2, result.coverage) == pytest.approx((40, 30, 10.5, 50.5, 20.5, 30 / 50.5))
    assert [g.unique_m2 for g in result.opportunities] == pytest.approx([9., 1.5])
    assert diversity([replace(g, unique_m2=3) for g in groups] + [groups[0]])[:3] == pytest.approx((2., 0., 1/3))
    assert fresh_gain(.2, 3, 100) == pytest.approx(16.)
    progress.episode.conversions.clear()
    progress.episode.continuations.clear()
    result = estimator.attribute(snap, progress, tuple(replace(g, far_share=1.) for g in groups))
    assert result.size_interval == pytest.approx((40., 71.5))
    progress.update_groups(result)
    progress.start_attempt(groups[0], 3.)
    progress.finish_attempt("service_failure")
    assert not progress.floor.attempts
    progress.start_attempt(groups[0], 3.)
    progress.floor.search_actions = 30
    assert progress.stalled_attempt
    progress.finish_attempt("stall")
    assert progress.floor.groups[0].failures == 1 and not progress.episode.conversions
    progress.start_attempt(progress.floor.groups[0], 3.)
    progress.attempt.classified = frozenset(range(30))
    progress.floor.mapped |= frozenset(range(15))
    progress.floor.groups += (replace(groups[1], unknown=frozenset(range(3000, 3100))),)
    progress.finish_attempt("discovered", viewed=True)
    assert not progress.floor.groups[0].failures and progress.episode.conversions == [.5]
    assert progress.episode.continuations == pytest.approx([100/1800])


def test_resolved_wall_and_pending_evidence():
    plan = room_with_doorway().wall(8, -5, 8.1, 5).settle(7.2, -.3, 7.5, .3)
    world = plan.world()
    x, y = world.world_to_grid(6.95, 0.)
    bid = FrontierBid(0, 42, (x, y), (6.95, 0.), (6.95, 0.), frozenset((y * world.width + x,)), d_m=6.95)
    snap = PlanningSnapshot(0, 0, 1, 0, (0., 0.), 0., world, world, plan.settled, plan.settled,
                            np.zeros_like(plan.grid, float), 0, (bid, replace(bid, node_id=43)))
    p = FloorProgress(EpisodeState(500), FloorState(0, 0))
    p.observe(snap, True)
    g, = FloorExplorationEstimator().estimate(snap, p).opportunities
    assert len(g.member_keys) == 2 and g.p is None and g.semantic_weight == 1
    assert all(not plan.settled.flat[i] and i % world.width < 180 for i in g.unknown)
    assert 0 <= g.sector <= 7 and math.isfinite(g.heading)


def test_squeeze_only_doorway_is_not_exhaustion():
    p, ep = make_policy()
    obs = frame(ep, 0)
    w = (Plan().free(-2, -2, 2, 2).free(2, -.2, 4, .2)
         .wall(2, -3, 4, -.2).wall(2, .2, 4, 3).free(4, -2, 6, 2).world())
    p.mapping.update(obs)
    p.last_observed_world = w
    p.sight.observe(obs, w)
    p.frontiers.refresh(obs, w, on_floor=True)
    snap = capture(p, obs, w, 0, squeeze=True)
    assert any(b.source == "squeeze" and b.xy[0] > 4 for b in snap.bids)
