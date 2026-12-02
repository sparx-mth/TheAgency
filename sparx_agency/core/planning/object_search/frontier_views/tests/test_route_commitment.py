"""Live frontier legs on observed maps: no simulator, model service or goal oracle."""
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


def test_missing_extraction_does_not_cancel_a_safe_path_or_prevent_object_takeover(monkeypatch):
    p, ep, model = two_gaps(monkeypatch, [.9, .1])
    monkeypatch.setattr(p.glances, 'apply', lambda *args: pytest.fail('optional glance interrupted a frontier leg'))
    first = p.plan(frame(ep, 0, depth=np.nan))
    observe = p.frontiers.observe
    monkeypatch.setattr(p.frontiers, 'observe', lambda obs, world, clusters: observe(obs, world, ()))
    held = p.plan(frame(ep, 1, depth=np.nan))
    assert not p.frontiers.nodes and held.waypoints == first.waypoints
    assert held.info['frontier_id'] == first.info['frontier_id'] and held.info['route'] == 'committed_safe_route'
    later = 2 + p.route_settings.progress_timeout_steps
    assert p.plan(frame(ep, later, depth=np.nan)).waypoints == first.waypoints
    p.detector = FakeDetector('chair', duplicate=True)
    obs = frame(ep, later+1, depth=np.nan)
    obs.depth_m[200:280, 280:360] = .7
    assert p.plan(obs).info['kind'] == 'target_closing'
    assert p.frontiers.current is None and not p.frontiers.order
    assert p.solver.calls == 1 and len(model.questions) == 2


@pytest.mark.parametrize('block_goal', [False, True])
def test_new_obstacle_repairs_the_same_leg_unless_its_endpoint_is_unreachable(monkeypatch, block_goal):
    p, ep, model = two_gaps(monkeypatch, [.9, .1])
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
    assert command.waypoints != first.waypoints and command.info['route_replaced'] == 'route_obstructed'
    assert p.solver.calls == 1 + block_goal and len(model.questions) == 2


def test_newly_visible_cluster_waits_for_the_boundary(monkeypatch):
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


def test_exhausted_observed_map_terminates_without_a_fabricated_goal(monkeypatch):
    p, ep, _ = two_gaps(monkeypatch, [])
    monkeypatch.setattr(p.frontiers, 'plan', lambda *args: None)
    monkeypatch.setattr(p.fallback, 'plan', lambda *args, **kw: NavigationCommand.hold(
        info={'kind': 'fallback_hold', 'reason': 'no reachable observed floor'}))
    command = p.plan(frame(ep, 0, depth=np.nan))
    assert command.stop and not command.waypoints
    assert command.info['kind'] == 'exploration_exhausted' and command.info['reason'] == 'no reachable observed floor'
