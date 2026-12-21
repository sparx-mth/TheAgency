"""Scripted gate decisions, real signed tread raster, atlas, retreat and next-visit fences."""
from dataclasses import replace
import math

import numpy as np
import pytest

from sparx_agency.core.planning.object_search.multifloor.records import GateDecision, Option, StairEvidence
from sparx_agency.core.planning.object_search.tests.visual_floor_rig import sample, surface_stream, visual_agent
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction as A


def enter(monkeypatch, sign, limit=250):
    p, ep, agent = visual_agent(limit=limit)
    surface_stream(monkeypatch, p, sign)
    owner = p.visual_floors
    for i in range(6):
        agent.act(sample(ep, i, -.25 * (6 - i)))
    assert p.building.storey_confirmed and p.floor_guard.enabled and not p.building.allowed
    assert owner.state.confirmed_count == 1
    p.frontiers.calls = 7
    original = p._decision_with_fallback

    def inject(obs, world, confirmed):
        p._decision_with_fallback = original
        cells = owner.registry.grid.cells(np.array([[.5, .05], [.6, .05]]))
        path = tuple((i * .25, 0., i * .18 * sign) for i in range(5))
        e = StairEvidence(5, 0, 1, sign, (-.25, 0, 0), 0., 0. if sign > 0 else .52, "semantic",
                          cells, (.5, 0.), 0, (0., 0., 500., 400.), .9, 1000, 500, 400, 300, .72, 4, path,
                          overlap=.7, measured_cells=cells)
        p0 = owner.registry._record(e, 0., (4, .72))
        owner.registry._record(replace(e, step=6, pose_xyz=(0., 0., 0.)), 0., (4, .72))
        p0.entry = (0., 0., 0.)
        owner.state.selected_portal = p0.id
        quote = Option(p0.id, sign, entry_xy=p0.entry[:2], approach_actions=0, flight=35, exit=5, orientation=10,
                       buffer=8, upper_actions=58, expected_actions=50, feasible=True, H=owner.budget.available - 58)
        decision = GateDecision(6, 0, 1, "head", "SWITCH", "positive_switch", p0.id, 0, (), (quote,), ())
        token = owner.motion.authorize(obs, p0, quote, decision)
        assert token is not None
        command = owner.motion.commit(obs, token, 5)
        with pytest.raises(ObjNavInternalError):
            owner.motion.commit(obs, token, 5)
        return command

    monkeypatch.setattr(p, "_decision_with_fallback", inject)
    agent.act(sample(ep, 6, 0., pitch=math.pi / 3 if sign < 0 else 0.))
    assert p.mapping.atlas.in_transition and not p.building.transition.first_floor
    return p, ep, agent


@pytest.mark.parametrize("sign", [-1, 1])
def test_no_arrival_until_exit_and_fresh_stable_frame(monkeypatch, sign):
    p, ep, agent = enter(monkeypatch, sign, limit=250)
    owner = p.visual_floors
    source, lattice = p.frontiers, p.kinematic.lattice
    source_grid = p.mapping.worlds[0].grid.copy()
    before = p.mapping.map_revision
    for i in range(1, 20):
        obs = sample(ep, 6 + i, i * .25, sign * .18 * min(i, 15), math.pi / 3)
        decision = agent.act(obs)
        assert not p.closing.active and p.mapping.map_revision == before
        assert np.array_equal(p.mapping.worlds[0].grid, source_grid)
        if i < 18:
            assert not owner.state.new_switches and p.mapping.floor_id == 0
        if owner.state.new_switches:
            break
    assert p.mapping.floor_id == 1 and owner.state.closed == {0}
    assert len(p.building.completed) == len(p.mapping.atlas.connections) == 1
    assert owner.state.phase == "HANDOFF" and decision.action == A.LOOK_UP
    assert p.frontiers is not source and p.frontiers.calls == source.calls >= 7 and p.kinematic.lattice is not lattice
    assert p.frontiers.first_frame == obs.step + 1 and not owner.history.admissible(p.frame_log.records)
    assert p.floor_guard.spawn_z == pytest.approx(sign * 2.7)
    agent.act(sample(ep, obs.step + 1, obs.pose.x, obs.pose.z))
    assert p.mapping.map_revision == before + 1 and len(owner.history.admissible(p.frame_log.records)) == 1
    assert owner.budget.total == obs.step + 2 and owner.state.confirmed_count == 2
    assert all(r.first_step > obs.step for r in p.frontiers.ledger.nodes.values()) and owner.state.phase == "INITIALIZE"


@pytest.mark.parametrize("sign", [1, -1])
def test_retreat_is_verified_and_not_a_new_floor(monkeypatch, sign):
    p, ep, agent = enter(monkeypatch, sign, limit=250)
    owner, source = p.visual_floors, p.frontiers
    for i in range(1, 5):
        agent.act(sample(ep, i + 6, i * .25, sign * .18 * i))
    p.building.transition.failures = 4
    agent.act(sample(ep, 11, 1., sign * .72))
    assert owner.state.phase == "RETREAT"
    for i in range(1, 11):
        x = 1. - .25 * i
        agent.act(sample(ep, 11 + i, x, sign * .18 * max(0, 4 - i), math.pi/3, math.pi))
        if not p.building.traversing:
            break
    assert not p.building.traversing and not p.mapping.atlas.connections and not p.building.completed
    assert p.frontiers is source and owner.state.confirmed_count == 1 and not owner.state.closed
    assert owner.motion.records[-1].destination_id is None
    assert owner.registry.portals[owner.motion.records[-1].portal_id].failures == 1
    assert not owner.state.new_switches


def test_wrong_sign_and_unrecoverable_planning_fault_halt(monkeypatch):
    p, ep, agent = enter(monkeypatch, 1, limit=250)
    monkeypatch.setattr(p, "_explore", lambda *args: pytest.fail("planar fallback on a stair"))
    agent.act(sample(ep, 7, .25, -.35))
    agent.act(sample(ep, 8, .5, -.35))
    assert p.visual_floors.state.transaction.reason == "wrong_direction"
    def unavailable(obs):
        raise RuntimeError("lost trail")
    monkeypatch.setattr(p.building.transition, "plan", unavailable)
    assert agent.act(sample(ep, 9, .5, -.35)).action == A.STOP
    assert p._decision_command.info["kind"] == "SAFE_HALT" and not p._decision_command.info["target_confirmed"]


def test_support_raster_error_freezes_source_and_halts(monkeypatch):
    p, ep, agent = enter(monkeypatch, 1)
    before = p.mapping.map_revision
    def lost(*args):
        raise ValueError("unusable support")
    monkeypatch.setattr(p.building.terrain, "update", lost)
    monkeypatch.setattr(p, "_explore", lambda *args: pytest.fail("planar navigation on a missing raster"))
    assert agent.act(sample(ep, 7, .25, .18)).action == A.STOP
    assert p.visual_floors.stop_reason == "SAFE_HALT" and p.mapping.map_revision == before
    assert p.visual_floors.state.transaction.reason == "support_failure"


def test_unplanned_departure_freezes_without_claiming_or_rebasing(monkeypatch):
    p, ep, agent = visual_agent()
    surface_stream(monkeypatch, p, 1)
    for i in range(6):
        agent.act(sample(ep, i, -1.5 + .25*i))
    before = p.mapping.map_revision
    agent.act(sample(ep, 6, 0., -.51))
    assert p.visual_floors.state.transaction.kind == "accidental" and p.building.phase == "RETREAT"
    assert p.mapping.map_revision == before and p.floor_guard.spawn_z == 0.
    assert not p.visual_floors.last_frame.eligible


def test_stationary_small_landing_and_blank_depth_do_not_confirm(monkeypatch):
    p, ep, agent = enter(monkeypatch, 1)
    t = p.building.terrain
    for i in range(7, 11):
        agent.act(sample(ep, i, 1., 1.6, yaw=i * .4))
        assert p.building.traversing
    t.samples.clear()
    monkeypatch.setattr(t, "_surfaces", lambda obs: (np.empty((0, 3)), np.empty(0, bool)))
    for i in range(11, 16):
        agent.act(sample(ep, i, 1. + (i - 10) * .25, 1.6))
    assert p.building.traversing and not p.mapping.atlas.connections
    assert not t.permits(sample(ep, 15, 2.25, 1.6).pose, .25)


def test_forward_refusals_belong_only_to_trail_and_six_halt(monkeypatch):
    p, ep, agent = enter(monkeypatch, 1)
    owner = p.visual_floors
    obs = sample(ep, 7, 0.)
    owner.motion._retreat(obs, "test")
    for i in range(7, 13):
        obs = replace(obs, step=i)
        owner.last_action = A.MOVE_FORWARD
        p.notify_blocked(obs)
        p.notify_blocked(obs)
        result = agent.act(obs)
    assert result.action == A.STOP and p._blocked == 6
    assert not p.mapping._bumps and p.kinematic.stats["refused"] == 0
    assert not owner.state.new_switches and p._decision_command.info["kind"] == "SAFE_HALT"


def test_unsettled_retreat_cannot_resume_planar_search(monkeypatch):
    p, ep, agent = enter(monkeypatch, 1)
    owner = p.visual_floors
    owner.motion._retreat(sample(ep, 7, 0.), "blocked")
    # A refusal cannot promote a trail point or re-enter search.
    for i in range(7, 11):
        agent.act(sample(ep, i, 0., yaw=i * .3))
    assert p.building.traversing and not p.building.completed
    assert owner.state.phase == "RETREAT"


@pytest.mark.parametrize("sign", [-1, 1])
def test_spawn_near_a_real_floor_is_not_a_strategic_switch(monkeypatch, sign):
    p, ep, agent = visual_agent(limit=80, multifloor={"spawn_leave_after_actions": 1})
    terrain = p.building.terrain
    monkeypatch.setattr(terrain, "_candidate_paths", lambda pose: setattr(terrain, "candidates", [
        dict(direction=sign, rise_m=.54, path=[(0, 0, 0), (.75, 0, sign * .54)])]))
    monkeypatch.setattr(terrain, "measured_plateau", lambda pose: abs(pose.z) >= .54)
    terrain.plateau_area = p.mapping.atlas.plateau_observer = lambda pose: 5. if abs(pose.z) >= .54 else 1.
    terrain.stair_distance = lambda pose: 1.
    p.frontiers.calls = 9
    for step in range(8):
        i = max(0, step - 1)
        agent.act(sample(ep, step, i * .25, sign * min(i, 3) * .18))
    s = p.visual_floors.state
    assert s.confirmed_count == 1 and not s.new_switches and not s.closed
    assert s.active_floor == 1 and p.frontiers.first_frame == 8 and p.frontiers.calls == 9
    assert not p.visual_floors.history.admissible(p.frame_log.records)
    assert [f.id for f in p.mapping.atlas._eligible()] == [1]
