"""A hypothesis is not a measured connection or permission to step onto a stair."""
from dataclasses import replace
import math

import numpy as np
import pytest

from sparx_agency.core.localization.floor_atlas import MultiFloorParams
from sparx_agency.core.planning.object_search.frontier_views.tests.rig import Plan, pose
from sparx_agency.core.planning.object_search.multifloor.portal_registry import (
    PortalRegistry, flight_geometry, local_path, reliability)
from sparx_agency.core.planning.object_search.multifloor.records import (
    EpisodeState, PlanningSnapshot, PortalState, StairEvidence)
from sparx_agency.core.planning.object_search.perception.stair_semantics import EvidenceGrid
from sparx_agency.core.planning.object_search.tests.fixtures import episode, frame
from sparx_agency.core.planning.object_search.world_model.stair_terrain import StairTerrain


def registry():
    return PortalRegistry(EpisodeState(500, active_floor=0), EvidenceGrid((-10., -10.), 400, 400))


def evidence(sign=1):
    path = tuple((i * .25, 0., sign * .18 * max(0, i - 3)) for i in range(8))
    cells = frozenset(range(80220, 80245))
    return StairEvidence(0, 0, 0, sign, (0., 0., 0.), 0., .52 if sign < 0 else 0., "semantic", cells, (1., 0.),
                         0, (0., 0., 100., 100.), .8, 50, 200, 50, 50, .72, 4, path,
                         overlap=.25, measured_cells=cells)


def test_independent_hits_expiry_blacklist_and_sign():
    r, e = registry(), evidence()
    p = r._record(e, 0., (4, .72))
    for step in (0, 1, 2):
        assert r._record(replace(e, step=step), 0.) is p
    assert p.independent_hits == 1 and not r.eligible(p, 2)
    r._record(replace(e, step=3, yaw=math.pi / 6), 0.)
    p.entry = p.measured_entry
    assert r.eligible(p, 3)
    r._record(replace(e, step=4, pitch=-math.pi / 6), 0.)
    assert p.reliability == pytest.approx(.93) == reliability(.8, .25, 4, 3, 0)
    opposite = r._record(evidence(-1), 0., (4, .72))
    assert opposite.id != p.id
    assert r._record(replace(e, floor_id=1), 2.7).id not in (p.id, opposite.id)
    reverse = replace(e, path_xyz=tuple((1. - x, y, z) for x, y, z in e.path_xyz))
    assert r._record(reverse, 0.).id != p.id
    r.defer(p, 5, "blocked", physical=True)
    assert not r.eligible(p, 6)
    r._expire(p, 105)
    assert not p.independent_hits and not r.eligible(p, 105)
    assert r._record(replace(e, step=106), 0., (4, .72)) is p
    r.defer(p, 107, "stall", physical=True)
    assert not r.eligible(p, 300) and p.failures == 2


def test_depth_proposal_and_distinct_flat_rejection():
    r = registry()
    e = replace(evidence(-1), source="inverted", path_xyz=())
    p = r._record(e, 0.)
    obs = frame(episode(), 0)
    flat = np.array([(1 + x * .06, y * .06, 0.) for x in range(5) for y in range(5)])
    assert not r.clear_view(p, obs, flat[:5], True, False)
    assert not r.clear_view(p, obs, flat, True, False)
    assert not r.clear_view(p, obs, flat, True, False)
    assert not r.eligible(p, 1) and not p.independent_hits
    assert r.clear_view(p, replace(obs, pose=pose(0, 0, pitch_deg=30)), flat, True, False)
    assert p.state == PortalState.REJECTED
    r._record(replace(evidence(-1), step=100), 0., (4, .72))
    assert p.state == PortalState.REJECTED
    r._record(replace(evidence(-1), step=101, yaw=.6), 0., (4, .72))
    assert p.state == PortalState.CONFIRMED


def test_entry_and_stand_cannot_snap_through_wall():
    r = registry()
    p = r._record(evidence(), 0., (4, .72))
    w = Plan().free(-3, -3, 3, 3).wall(0, -3, .1, 3).world()
    cost = np.where(np.indices(w.grid.shape)[1] < 100, 0., np.inf)
    snap = PlanningSnapshot(0, 0, 1, 0, (-1., 0.), 0., w, w, None, None, cost, 0, cost=cost)
    r.locate(snap, lambda portal: True)
    assert p.entry is None and p.inspection_xy is None
    assert not flight_geometry([(0, 0, 0), (0, 0, .5)], 1, 0.)


@pytest.mark.parametrize("sign", [-1, 1])
def test_local_measured_profile_and_trial_raster(sign):
    t = StairTerrain(MultiFloorParams(), .1, .18, .88)
    t.samples = {(x, y, 0): (sign * .18 * max(0, (x - 3) // 3), 0, True)
                 for x in range(-2, 19) for y in range(-4, 5)}
    trial = t.traversal_grid(pose(0, 0))
    grid = registry().grid
    near = grid.cells(np.array([[1.2, .05]]))
    match = local_path(trial, sign, 0., near, grid)
    assert match and match[1] >= 3 and not t.traversing and t.world is None
    assert local_path(trial, -sign, 0., near, grid) is None
    assert local_path(trial, sign, 0., grid.cells(np.array([[1.2, 2.]])), grid) is None
    trial.measured[:] = False
    assert local_path(trial, sign, 0., near, grid) is None
