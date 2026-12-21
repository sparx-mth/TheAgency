"""Hand-computed prefixes and real undirected pricing matrices without touching the solver."""
from dataclasses import replace

import numpy as np
import pytest

from sparx_agency.core.planning.object_search.frontier_views.tests.rig import Plan
from sparx_agency.core.planning.object_search.multifloor.action_budget import ActionBudget
from sparx_agency.core.planning.object_search.multifloor.records import (
    EpisodeState, FloorEstimate, FrontierBid, Opportunity, PlanningSnapshot, Portal)
from sparx_agency.core.planning.object_search.multifloor.terminal_options import DEPOT, Metric, PricingError, TerminalOptions
from sparx_agency.core.planning.object_search.multifloor.transition_cost import TransitionCostEstimator
from sparx_agency.core.planning.object_search.tests.fixtures import body_actions
from sparx_agency.core.planning.routing.rpt_star.objective import expected_cost


def snapshot(count=2):
    w = Plan().free(-4, -2, 9, 2).world()
    cost = np.where(w.grid == w.values.free, 1., np.inf)
    keys = range(count)
    bids = tuple(FrontierBid(0, i, w.world_to_grid(i*.5+1, 0), (i*.5+1, 0), (i*.5+1, 0), frozenset(),
                             raw_p=.4, status="scored", d_m=i*.5+1) for i in keys)
    return PlanningSnapshot(0, 1, 1, 0, (0., 0.), 0., w, w, None, None, cost, 0, bids, tuple(keys)[:12],
                            tuple(keys)[12:], "rpt_star", "search", "solved", "optimal", cost=cost,
                            preferred_cost=cost, depot_cell=w.world_to_grid(0, 0))


def test_leaf_metric_and_true_zero_edges():
    snap = snapshot()
    keys = {("visual", 7): (1., 0.), ("geometric", 7): (1., 0.), ("portal", 7): (1., 0.),
            ("portal", 8): (5., 0.)}
    metric = Metric(snap, keys, {("portal", 7): 15., ("portal", 8): 15.5})
    c = metric.matrix
    assert np.isfinite(c).all() and np.array_equal(c, c.T) and not c.diagonal().any()
    for k in range(len(c)):
        assert (c <= c[:, k, None] + c[k, :] + 1e-9).all()
    assert metric.distance(("visual", 7), ("geometric", 7)) == 0.
    assert metric.distance(("visual", 7), ("portal", 7)) == 15.
    assert metric.distance(("portal", 7), ("portal", 8)) == pytest.approx(34.5)
    assert metric.distance(DEPOT, ("portal", 8)) == pytest.approx(20.5)
    assert expected_cost([0, 1, 2], [0., .2, .9], c) == expected_cost([0, 1, 2], [0., .2, .1], c)
    with pytest.raises(PricingError):
        Metric(snap, {("portal", 1): (9.05, 0.)})
    with pytest.raises(PricingError):
        Metric(replace(snap, depot_cell=(101, 100)), keys)


@pytest.mark.parametrize("sign,leaf,expected,upper", [(1, 15., 80, 92), (-1, 15.5, 82, 98)])
def test_quote_and_all_prefixes(sign, leaf, expected, upper):
    snap = snapshot()
    b = ActionBudget(EpisodeState(500))
    estimator = TransitionCostEstimator(body_actions(True))
    portal = Portal(3, 0, sign, 0., (5., 0.), entry=(5., 0., 0.))
    result = TerminalOptions(estimator).evaluate(snap, FloorEstimate(), [portal], b)
    assert [opt.k for opt in result.options] == [0, 1, 2]
    first, second, third = result.options
    assert first.leaf_m == leaf and first.terminal_m == pytest.approx(leaf + 5)
    assert (first.expected_actions, first.upper_actions, first.H) == (expected, upper, 479 - upper)
    assert second.prefix_actions == 7 and third.prefix_actions == 12
    assert second.approach_actions == 16 and third.approach_actions == 14
    assert estimator.quote(portal, 5., (0, 0), 0., 0, 500, exact_actions=23).expected_actions == expected + 3
    bad = replace(portal, entry=(9.1, 0., 0.))
    assert TerminalOptions(estimator).evaluate(snap, FloorEstimate(), [bad], b).options[0].veto == "no_usable_entry"


def test_capped_and_pending_tails_partial_budget_and_shared_group():
    snap = snapshot(14)
    snap = replace(snap, bids=snap.bids[:-1] + (replace(snap.bids[-1], status="pending", raw_p=None),))
    groups = [Opportunity(i, (b.key,), b.xy, 0., 0, frozenset(), frozenset(), high_gain=1., representative=b.key)
              for i, b in enumerate(snap.bids)]
    groups[0] = replace(groups[0], member_keys=(("visual", 0), ("visual", 1)))
    del groups[1]
    estimate = FloorEstimate(opportunities=tuple(groups), unused_m2=2.)
    pricing = TerminalOptions(TransitionCostEstimator(body_actions(True)))
    result = pricing.evaluate(snap, estimate, [], ActionBudget(EpisodeState(500)))
    assert len(result.legs) == 14 and not result.options
    assert result.legs[1].actions == 5 and result.legs[1].gain == 0.
    assert result.stay == 15. and result.route_gain == 13.
    assert pricing.evaluate(snap, estimate, [], ActionBudget(EpisodeState(24))).stay == pytest.approx(3/7)
    assert not replace(snap, route_source="fallback").trusted_order
    assert not replace(snap, solver_source="fallback").trusted_order
    assert snap.trusted_order and len(snap.ordered_ids) == 12 and snap.bids[-1].raw_p is None


def test_bends_and_reverse_edge_only_charge_measured_flight():
    model = TransitionCostEstimator(body_actions(True))
    portal = Portal(1, 0, 1, 0., (1., 1.), entry=(0., 0., 0.), edge_id=3, previous_flight_actions=19,
                    path=((0., 0., 0.), (1., 0., 0.), (1., 1., 0.)))
    quote = model.quote(portal, 0., (0., 0.), 0., 200, 500, align=0, validation=0)
    assert quote.flight == 24 and quote.expected_actions == 39


def test_source_residual_priced_only_from_real_incident_exit():
    pricing = TerminalOptions(TransitionCostEstimator(body_actions(True)))
    snap = snapshot(1)
    g = Opportunity(1, (("visual", 0),), (1., 0.), 0., 0, frozenset(), frozenset(),
                    p=.5, quality=1., through=1., low_gain=30., representative=("visual", 0))
    estimate = FloorEstimate(opportunities=(g,))
    assert pricing.residual(snap, estimate, [(0., 0., 0.)], 7) == 15.
    assert pricing.residual(snap, estimate, [(0., 0., 0.)], 3) == pytest.approx(45 / 7)
    assert pricing.residual(snap, estimate, [(9.1, 0., 0.)], 80) is None
    attempted = replace(estimate, opportunities=(replace(g, attempts=1),))
    assert pricing.residual(snap, attempted, [(0., 0., 0.)], 80) is None
