"""Visual MP3D recovery interactions using the existing map, atlas and converter."""
from dataclasses import replace
import math

import numpy as np
import pytest

from sparx_agency.core.planning.environment import OccupancyGrid2D
from sparx_agency.core.planning.object_search.tests.fixtures import FakeDetector
from sparx_agency.core.planning.object_search.tests.pigeon_fixtures import at, pigeon_policy
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction as A
from sparx_agency.core.planning.objnav.types.pose import AgentPose


@pytest.mark.parametrize('sign', [-1, 1])
def test_cumulative_departure_walks_the_source_trail_not_a_veto_loop(sign):
    """X7HyMhZNoso/66: each remeasure is small, together they exceed the bound. O(frames)."""
    det = FakeDetector('chair', 0.)
    p, ep = pigeon_policy(method='ascent', detector=det)
    b, atlas = p.building, p.mapping.atlas
    b.terrain.plateau_area = atlas.plateau_observer = lambda pose: 12.
    p.plan(at(ep, 0))
    b.storey_confirmed = True
    for step, z in enumerate([0., .22, .22, .22, .22, .37, .37, .37, .37, .51, .51], 1):
        p.plan(replace(at(ep, step), pose=AgentPose(step * .25, 0., sign * z)))
    assert not atlas.in_transition
    obs = replace(at(ep, 12), pose=AgentPose(3., 0., sign * .51))
    cmd = p.plan(obs)
    assert p.floor_guard.spawn_z == 0. and p.floor_guard.bound_m == .5
    assert atlas.elevation_m == pytest.approx(sign * .37)
    assert atlas.in_transition and b.retreating and cmd.info['kind'] == 'RETREAT'
    assert cmd.waypoints[-1][0] < obs.pose.x and not b.allowed and b.transition is None
    det.confidence = .95
    assert p.plan(replace(obs, step=13)).info['kind'] == 'RETREAT' and not p.closing.active
    det.confidence = 0.
    p.plan(replace(obs, step=14, pose=AgentPose(2., 0., sign * .37)))
    assert not b.retreating and not atlas.in_transition and not p.floor_guard.off_plane
    assert len(atlas.floors) == 1
    returned = replace(obs, step=15, pose=AgentPose(2., 0., sign * .37))
    p.plan(returned)
    for x in (2.5, 2.75, 3.):
        assert not p.floor_guard.goal_allowed(returned, p.last_world, (x, 0.), 'frontier')
    assert p.floor_guard.goal_allowed(returned, p.last_world, (2., 0.), 'frontier')
    assert p.floor_guard.goal_allowed(returned, p.last_world, (1.75, 0.), 'frontier')


def test_budget_stop_still_wins_over_a_return_to_floor():
    """A pending trail motion may never spend slot 500. O(1)."""
    p, ep = pigeon_policy(method='ascent', max_steps=2, detector=FakeDetector('chair', 0.))
    p.plan(at(ep, 0))
    p.building.storey_confirmed = True
    p.mapping.atlas.begin_transition(AgentPose(0., 0., .6))
    cmd = p.plan(replace(at(ep, 1), pose=AgentPose(.25, 0., .6)))
    assert cmd.stop and cmd.info['kind'] == 'last_step_stop'


def test_unplanned_frontier_cannot_retry_a_refused_forward(monkeypatch):
    """8194nk5LbLH/29: changing the goal doesn't change a refused primitive. O(grid)."""
    p, ep = pigeon_policy(method='ascent', detector=FakeDetector('chair', 0.))
    p.plan(at(ep, 0))
    original = p.last_world
    world = OccupancyGrid2D(np.full_like(original.grid, original.values.free), original.params, values=original.values)
    p.last_world = world
    p.floor_guard.mask = None  # replaced the original wall and its drop mask with an all-free test map
    monkeypatch.setattr(p.kinematic, '_replan', lambda *a: None)
    obs = at(ep, 1)
    p.kinematic.note_refused(obs)
    assert p._navigate(obs, world, (2., 0.), 'frontier', planner=p.squeeze_planner) is None
    assert p.route_memory.cleared == 'refused_fallback_step'
    assert p._navigate(obs, world, (3., 0.), 'frontier/18') is None
    # x8F5xyUWy9e/19: escape has just turned one tick away. A new
    # waypoint command must not turn back into the same refused translation.
    turned = at(ep, 2, yaw=ep.action_spec.turn_angle_rad)
    assert p._navigate(turned, world, (3., 0.), 'frontier') is None
    assert p.route_memory.path is None and p._route is None and p._goal is None
    assert p._navigate(turned, world, (0., 2.), 'frontier') is not None, 'turns remain legal'
    later = at(ep, p.settings.kinematic.refused_move_actions + 2)
    assert p._navigate(later, world, (2., 0.), 'frontier') is not None


def test_vetoed_escape_heading_is_not_offered_again_as_the_best_probe():
    """Refusals during planning are not collisions. O(turns × ray length)."""
    p, ep = pigeon_policy(method='ascent', detector=FakeDetector('chair', 0.))
    p.plan(at(ep, 0))
    original = p.last_world
    world = OccupancyGrid2D(np.full_like(original.grid, original.values.free), original.params, values=original.values)
    p.last_world = world
    p.floor_guard.mask = np.zeros_like(world.grid, bool)
    x, y = world.world_to_grid(ep.action_spec.forward_step_m, 0.)
    p.floor_guard.mask[y, x] = True
    obs = at(ep, 1)
    assert p.filter_action(obs, A.MOVE_FORWARD) == A.TURN_LEFT
    candidates = p.escape.candidates(obs, world)
    assert candidates and all(abs(c['heading']) > .1 for c in candidates)
    assert p.escape.stats['blocked'] == 0 and p._blocked == 0
    assert p.filter_action(at(ep, 2, yaw=math.pi), A.STOP) == A.STOP
