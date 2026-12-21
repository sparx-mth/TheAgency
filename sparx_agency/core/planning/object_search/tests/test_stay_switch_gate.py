"""The gate compares terminal gains, not wall time, search age or a staircase probability."""
from dataclasses import replace
import math

import pytest

from sparx_agency.core.planning.object_search.multifloor.action_budget import ActionBudget
from sparx_agency.core.planning.object_search.multifloor.floor_history import FloorHistory
from sparx_agency.core.planning.object_search.multifloor.portal_registry import PortalRegistry
from sparx_agency.core.planning.object_search.multifloor.records import (
    EpisodeState, FloorEstimate, FloorState, Option, Opportunity, Portal)
from sparx_agency.core.planning.object_search.multifloor.settings import VisualMultiFloorSettings
from sparx_agency.core.planning.object_search.multifloor.stay_switch_gate import (
    ReviewContext, StaySwitchGate, advantage, margin, winner)
from sparx_agency.core.planning.object_search.multifloor.terminal_options import Evaluation, Leg
from sparx_agency.core.planning.object_search.multifloor.transition_cost import TransitionCostEstimator
from sparx_agency.core.planning.object_search.tests.fixtures import body_actions
from sparx_agency.core.planning.object_search.tests.test_portal_registry import evidence
from sparx_agency.core.planning.object_search.tests.test_terminal_options import snapshot


def test_margin_arithmetic_exact_zero_and_delayed_exit():
    q = Option(0, 1, eta=.85, gain_stay=24., gain_destination=43., feasible=True, upper_actions=80)
    assert advantage(q, 5.) == pytest.approx(7.55)
    assert advantage(replace(q, gain_stay=55.), 5.) == pytest.approx(-23.45)
    assert winner([replace(q, delta=0.), replace(q, delta=1e-10)]) is None
    q0 = replace(q, eta=.8, gain_stay=25., gain_destination=40.)
    q1 = replace(q0, k=1, gain_prefix=12., gain_destination=32.)
    assert [advantage(q, 5.) for q in (q0, q1)] == pytest.approx([2., 7.6])
    best = winner([replace(q, delta=advantage(q, 5.)) for q in (q0, q1)])
    assert best.k == 1
    assert winner([replace(best, portal_id=9, direction=-1), best]) is best


def rig(strategy="terminal"):
    s = EpisodeState(500)
    settings = VisualMultiFloorSettings(mode="shadow", strategy=strategy)
    history = FloorHistory(s, settings)
    history.bind(0, 0., 0)
    registry = PortalRegistry(s, None, settings)
    registry.portals[0] = Portal(0, 0, 1, 0., (2., 0.), entry=(2., 0., 0.), axis_yaw=0.,
                                 independent_hits=2, last_geometry_step=100, reliability=.85, risers=4, rise_m=.72,
                                 evidence_keys=[replace(evidence(), step=99), replace(evidence(), step=100, yaw=.6)])
    return StaySwitchGate(ActionBudget(s, settings=settings), history, registry,
                          TransitionCostEstimator(body_actions(True), settings=settings))


ESTIMATE = FloorEstimate(inspected_m2=35., coverage=.8, size_interval=(40., 50.), Y20=.05, Y60=.2, Yall=.3,
                         fresh_low=.5, sample_count=6)


def review(gate, t, *, estimate=ESTIMATE, order=None, gains=(50.,), stay=15., yaw=0., search=80, **kwargs):
    gate.state.t, gate.state.charged_through = t, t - 1
    snap = replace(order or snapshot(), step=t, inventory_step=t, yaw=yaw)
    ctx = ReviewContext("test", search, (0., 0., 0.), 0., 1, 12, **kwargs)
    opts = tuple(Option(0, 1, k=k, entry_cell=(120, 100), approach_actions=20, upper_actions=80, H=399-t-10*k,
                        flight=35, exit=5, orientation=10, align=5, validation=5, buffer=12, prefix_actions=10*k,
                        eta=.85, feasible=True, gain_stay=stay, gain_destination=value, gain_prefix=min(stay, 12.*k))
                 for k, value in enumerate(gains))
    legs = (Leg(("visual", 0), 0, 1., 10, 10, 0., 12., 12.),) if snap.ordered_ids else ()
    return gate.review(snap, estimate, Evaluation(opts, legs, stay, stay, 0.), ctx)


def test_votes_have_separation_expiry_and_veto():
    g = rig()
    first = review(g, 100)
    assert first.action == "STAY" and first.vote_count == 1
    assert review(g, 100, yaw=1.) is first
    assert review(g, 107, yaw=math.pi/6).action == "STAY"
    assert review(g, 108).action == "STAY"
    assert review(g, 109, yaw=-math.pi/6).action == "SWITCH"
    g = rig()
    review(g, 100)
    assert review(g, 125, yaw=1.).vote_count == 1
    assert review(g, 133, target=True).reasons == ("local_target",) and not g.state.pending_vote
    assert review(g, 140).vote_count == 1
    assert review(g, 149, services=False).reasons == ("service_backoff",)
    assert review(g, 160, opening=True).vote_count == 1


def test_no_stair_missing_inputs_stale_solver_and_protected_bids():
    g = rig()
    g.registry.portals.clear()
    assert review(g, 100, gains=()).reasons == ("no_portal",)
    for estimate in (replace(ESTIMATE, sample_count=1), replace(ESTIMATE, coverage=None), replace(ESTIMATE, valid=False)):
        assert not review(rig(), 100, estimate=estimate).vote_count
    assert not review(rig(), 100, order=replace(snapshot(), route_source="fallback")).vote_count
    snap = snapshot()
    snap = replace(snap, bids=(replace(snap.bids[0], raw_p=.7, quality=.5, through=1.), snap.bids[1]))
    group = Opportunity(0, (("visual", 0),), (1., 0.), 0., 0, frozenset(), frozenset(), unique_m2=1.)
    assert "local_opportunity" in review(rig(), 100, order=snap, estimate=replace(ESTIMATE, opportunities=(group,))).reasons
    assert review(rig(), 100, gains=(40., 32.), stay=25.).k == 1
    assert review(rig(), 100, search=230, stay=70.).reasons == ("no_advantage",)
    assert margin(ESTIMATE, 100, 200) < margin(replace(ESTIMATE, Y20=.5), 100, 200)


def test_two_empty_confirmed_reviews_require_real_survey_and_min_dwell():
    g = rig()
    empty = replace(ESTIMATE, sample_count=0)
    def ask(t, **kw):
        return review(g, t, estimate=empty, order=snapshot(0), gains=(None,), stay=0., **kw)
    assert ask(100).action == "STAY" and g.survey_due
    assert ask(108).action == "STAY" and not g.exhausted
    assert ask(109, survey_step=108, survey_answered=True, search=19).action == "STAY"
    assert ask(110, survey_step=108, survey_answered=True).action == "SWITCH"
    assert ask(111, route_progress=True).action == "STAY" and not g.exhausted
    assert ask(120, services=False).action == "STAY" and not g.survey_due


def test_exact_boundary_and_fixed_comparisons():
    g = rig()
    p = g.registry.portals[0]
    for step, horizon in ((200, 199), (339, 60), (340, 59)):
        q = g.cost.quote(p, 2.25, (0., 0.), 0., step, 500)
        assert q.upper_actions == 80 and q.H == horizon
        assert q.t_latest == 339 and q.t_preferred == 199 and q.feasible == (step <= 339)
    assert review(rig("fixed200"), 110, search=200, gains=(None,)).action == "SWITCH"
    assert review(rig("exhaustion"), 110, search=200).action == "STAY"


def test_return_needs_exhaustion_residual_and_two_independent_votes():
    s = EpisodeState(500)
    settings = VisualMultiFloorSettings(mode="active", allow_return=True)
    history = FloorHistory(s, settings)
    history.floors[1] = FloorState(1, -2.7)
    history.bind(0, 0., 0)
    history.previous, s.closed, s.last_new_direction = 1, {1}, 1
    history.edges = [(1, 0, 1, 42)]
    registry = PortalRegistry(s, None, settings)
    registry.portals[0] = Portal(0, 0, -1, 0., (1., 0.), entry=(1., 0., 0.), edge_id=42, destination=1,
                                 independent_hits=2, last_geometry_step=100, axis_yaw=0., reliability=.95,
                                 rise_m=.72, risers=4, evidence_keys=[replace(evidence(-1), step=99),
                                                                    replace(evidence(-1), step=100, yaw=.6)])
    gate = StaySwitchGate(ActionBudget(s, settings=settings), history, registry, TransitionCostEstimator(body_actions(True)))
    def check(step, actions, value):
        s.charged_through, s.t = step - 1, step
        opt = Option(0, -1, kind="return", feasible=True, approach_actions=0, entry_cell=(110, 100), eta=.95,
                     H=180, upper_actions=80, gain_stay=.5, gain_destination=value)
        snap = replace(snapshot(0), step=step, inventory_step=step)
        ctx = ReviewContext("empty", actions, (0., 0., 0.), 0., step, 12, survey_step=108, survey_answered=True)
        return gate.review(snap, ESTIMATE, Evaluation((opt,), (), .5, .5, 0.), ctx)
    assert not check(100, 60, 50.).vote_count
    assert not check(108, 59, 50.).vote_count
    assert not check(110, 60, None).vote_count
    assert check(112, 60, 50.).vote_count == 1
    assert check(120, 68, 50.).reasons == ("authorized_return",)
    s.returns_used = 1
    assert not check(130, 78, 50.).vote_count
