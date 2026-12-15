"""Live frontier legs on observed maps: no simulator, model service or goal oracle."""
from dataclasses import replace

import numpy as np
import pytest

from sparx_agency.core.planning.environment import OccupancyGrid2D
from sparx_agency.core.planning.objnav.types.command import NavigationCommand
from sparx_agency.core.planning.object_search.frontier_views.tests.test_live_search import two_gaps
from sparx_agency.core.planning.object_search.frontier_views.tests.rig import pose
from sparx_agency.core.planning.object_search.tests.fixtures import FakeDetector, frame


def test_arrival_uses_the_order_suffix_without_new_questions_or_a_solve(monkeypatch):
    p, ep, model = two_gaps(monkeypatch, [.9, .1], map_size_m=30)
    first = p.plan(frame(ep, 0, depth=np.nan))
    head, tail = p.frontiers.order
    assert first.info['frontier_id'] == head
    next_command = p.plan(frame(ep, 1, depth=np.nan, pose=pose(*first.info['frontier_goal'])))
    assert next_command.info['frontier_id'] == tail and p.frontiers.order == [tail]
    assert p.solver.calls == 1 and len(model.questions) == 2 and p._plan_calls == 2


def test_call_at_arrival_invalidates_even_an_identical_bid_snapshot(monkeypatch):
    p, ep, _ = two_gaps(monkeypatch, [.9, .1], map_size_m=30)
    first = p.plan(frame(ep, 0, depth=np.nan))
    head, tail = p.frontiers.order
    assert first.info['frontier_id'] == head

    def unchanged_reply(*args):
        p.frontiers.calls += 1  # Same score (or a failed request): no bid changes.

    monkeypatch.setattr(p.frontiers, 'score', unchanged_reply)
    command = p.plan(frame(ep, 1, depth=np.nan, pose=pose(*first.info['frontier_goal'])))
    assert command.info['frontier_id'] == tail and p.solver.calls == 2


@pytest.mark.parametrize('commitment', [None, 'rigid', 'softened'])
def test_missing_extraction_respects_commitment_and_target_takeover(monkeypatch, commitment):
    soft = commitment == 'softened'
    settings = {'frontier_lifecycle': {'commitment': commitment}} if commitment else {}
    p, ep, model = two_gaps(monkeypatch, [.9, .1], **settings)
    assert p.settings.frontier_lifecycle.commitment == (commitment or 'rigid')
    monkeypatch.setattr(p.glances, 'apply', lambda *args: pytest.fail('optional glance interrupted a frontier leg'))
    first = p.plan(frame(ep, 0, depth=np.nan))
    observe = p.frontiers.observe
    head, tail = p.frontiers.order
    cell = p.frontiers.nodes[head].cell
    monkeypatch.setattr(p.frontiers, 'observe', lambda obs, world, clusters:
                        observe(obs, world, [c for c in clusters if c.cell != cell]))
    next_leg = p.plan(frame(ep, 1, depth=np.nan))
    assert next_leg.info['frontier_id'] == (tail if soft else head)
    assert (next_leg.waypoints != first.waypoints) == soft
    assert p.frontiers.ledger.nodes[head].retired_step is None and head in p.frontiers.scores
    p.detector = FakeDetector('chair', duplicate=True)
    obs = frame(ep, 2, depth=np.nan)
    obs.depth_m[200:280, 280:360] = .7
    assert p.plan(obs).info['kind'] == 'target_closing'
    assert p.frontiers.current is None and not p.frontiers.order
    assert p.solver.calls == 1 + soft and len(model.questions) == 2


@pytest.mark.parametrize('commitment', ['rigid', 'softened'])
def test_shifted_live_cell_does_not_revalue_its_cluster(monkeypatch, commitment):
    soft = commitment == 'softened'
    p, ep, model = two_gaps(monkeypatch, [.9, .1], frontier_lifecycle={'commitment': commitment})
    first = p.plan(frame(ep, 0, depth=np.nan))
    live = p.frontiers.target
    x, y = live.cell
    moved = replace(live, cell=(x-1, y), xy=p.last_world.grid_to_world(x-1, y))
    p.frontiers.nodes[live.node_id] = moved
    cmd = p.frontiers.plan(frame(ep, 1, depth=np.nan), p.last_world)
    assert cmd.info['frontier_id'] == first.info['frontier_id'] and cmd.waypoints[-1] == (moved.xy if soft else live.xy)
    assert len(model.questions) == 2 and p.solver.calls == 1 and p._plan_calls == 1 + soft


@pytest.mark.parametrize('commitment', ['rigid', 'softened'])
def test_frontier_offset_and_stall_follow_commitment_profile(monkeypatch, commitment):
    soft = commitment == 'softened'
    p, ep, _ = two_gaps(monkeypatch, [.9, .1], frontier_lifecycle={'commitment': commitment})
    head = p.plan(frame(ep, 0, depth=np.nan)).info['frontier_id']
    off = frame(ep, 1, depth=np.nan, pose=pose(0, 1.0))
    repaired = p.plan(off)
    assert repaired.info['frontier_id'] == head
    assert (repaired.info.get('route_replaced') == 'off_route') == soft
    late = p.route_settings.progress_timeout_steps + 2
    changed = p.plan(frame(ep, late, depth=np.nan, pose=off.pose))
    assert (changed.info['frontier_id'] != head) == soft
    assert (p.frontiers.retry_after.get(head, 0) > late) == soft
    assert p.frontiers.ledger.nodes[head].retired_step is None


@pytest.mark.parametrize('block_goal', [False, True])
@pytest.mark.parametrize('commitment', ['rigid', 'softened'])
def test_new_obstacle_repairs_the_same_leg_unless_its_endpoint_is_unreachable(monkeypatch, block_goal, commitment):
    p, ep, model = two_gaps(monkeypatch, [.9, .1], frontier_lifecycle={'commitment': commitment})
    first = p.plan(frame(ep, 0, depth=np.nan))
    head, tail = p.frontiers.order
    goal = first.info['frontier_goal']
    obstacle = goal if block_goal else first.waypoints[len(first.waypoints)//2]
    original = p.mapping.update

    def with_obstacle(obs, **options):
        world = original(obs, **options)
        x, y = world.world_to_grid(*obstacle)
        cells = world.grid.copy()
        cells[y-1:y+2, x-1:x+2] = world.values.occupied
        return OccupancyGrid2D(cells, world.params, values=world.values)

    monkeypatch.setattr(p.mapping, 'update', with_obstacle)
    command = p.plan(frame(ep, 1, depth=np.nan))
    assert command.info['frontier_id'] == (tail if block_goal else head)
    assert command.waypoints != first.waypoints
    missing = block_goal and commitment == 'softened'
    assert command.info['route_replaced'] == ('frontier_missing' if missing else 'route_obstructed')
    assert p.solver.calls == 1 + block_goal and len(model.questions) == 2


def test_distant_newly_visible_cluster_waits_for_the_boundary(monkeypatch):
    p, ep, model = two_gaps(monkeypatch, [.9, .1], map_size_m=30)
    observe = p.frontiers.observe

    def show_second_later(obs, world, clusters):
        if obs.step == 0:
            clusters = [c for c in clusters if world.grid_to_world(*c.cell)[1] < 0]
        observe(obs, world, clusters)

    monkeypatch.setattr(p.frontiers, 'observe', show_second_later)
    first = p.plan(frame(ep, 0, depth=np.nan))
    assert len(model.questions) == 1
    held = p.plan(frame(ep, 1, depth=np.nan))
    assert held.info['frontier_id'] == first.info['frontier_id'] and p.frontiers.ledger.pending()
    assert len(model.questions) == p.solver.calls == 1
    next_command = p.plan(frame(ep, 2, depth=np.nan, pose=pose(*first.info['frontier_goal'])))
    assert next_command.info['frontier_id'] != first.info['frontier_id']
    assert len(model.questions) == p.solver.calls == 2


@pytest.mark.parametrize('commitment,bid,switch', [('rigid', .95, False), ('softened', .95, True), ('softened', .51, False)])
def test_new_reachable_neighbor_needs_a_material_advantage_and_a_winning_tour(monkeypatch, commitment, bid, switch):
    p, ep, model = two_gaps(monkeypatch, [.5, bid], map_size_m=30, frontier_lifecycle={'commitment': commitment})
    observe = p.frontiers.observe
    def show_second_later(obs, world, clusters):
        observe(obs, world, clusters if obs.step else [c for c in clusters if world.grid_to_world(*c.cell)[1] < 0])
    monkeypatch.setattr(p.frontiers, 'observe', show_second_later)
    at = pose(3.55, 0)
    first = p.plan(frame(ep, 0, depth=np.nan, pose=at)).info['frontier_id']
    for step in (1, 4, 8, 12):
        last = p.plan(frame(ep, step, depth=np.nan, pose=at)).info['frontier_id']
        assert (last != first) == (switch and step >= 4)
    assert len(model.questions) == (2 if commitment == 'softened' else 1) and p.solver.calls == 1 + switch


def test_nonpassable_standing_point_is_not_priced_at_a_different_cell(monkeypatch):
    p, ep, _ = two_gaps(monkeypatch, [.9, .1])
    obs = frame(ep, 0, depth=np.nan)
    p.plan(obs)
    node, world = p.frontiers.target, p.last_world
    cells = world.grid.copy()
    x, y = node.cell
    cells[y, x] = world.values.occupied
    blocked = OccupancyGrid2D(cells, world.params, values=world.values)
    assert p.frontiers._order(obs, blocked, {node.node_id: node}) == []
    assert p.solver.calls == 1


@pytest.mark.parametrize('commitment', ['rigid', 'softened'])
def test_exhausted_observation_respects_commitment_profile(monkeypatch, commitment):
    p, ep, _ = two_gaps(monkeypatch, [.9, .1], frontier_lifecycle={'commitment': commitment})
    plan = p.frontiers.plan
    monkeypatch.setattr(p.frontiers, 'plan', lambda obs, world: plan(obs, world) if obs.step else None)
    monkeypatch.setattr(p.fallback, 'plan', lambda *args, **kw: NavigationCommand.hold(
        info={'kind': 'fallback_hold', 'reason': 'no reachable observed floor'}))
    command = p.plan(frame(ep, 0, depth=np.nan))
    assert not command.waypoints
    if commitment == 'rigid':
        assert command.stop and command.info['kind'] == 'exploration_exhausted'
    else:
        assert not command.stop and command.info['kind'] == 'fallback_hold'
        assert p.plan(frame(ep, 1, depth=np.nan)).info['frontier_id'] is not None
