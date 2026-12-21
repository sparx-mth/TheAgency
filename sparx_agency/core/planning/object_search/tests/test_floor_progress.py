"""Emitted-action and measured gain fixtures."""
from dataclasses import asdict, replace

import numpy as np
import pytest

from sparx_agency.core.planning.object_search.frontier_views.tests.rig import Plan
from sparx_agency.core.planning.object_search.multifloor.action_budget import ActionBudget
from sparx_agency.core.planning.object_search.multifloor.floor_history import FloorHistory
from sparx_agency.core.planning.object_search.multifloor.floor_progress import FloorProgress
from sparx_agency.core.planning.object_search.multifloor.records import EpisodeState, FloorState, PlanningSnapshot
from sparx_agency.core.planning.object_search.multifloor.settings import VisualMultiFloorSettings
from sparx_agency.core.planning.object_search.settings import RPTSettings
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction as A


def test_emitted_actions_and_last_slot():
    b = ActionBudget(EpisodeState(3))
    assert b.charge(0, "search", A.TURN_LEFT)
    assert not b.charge(0, "search", A.TURN_LEFT)
    assert b.charge(1, "closing", A.LOOK_DOWN)
    with pytest.raises(ObjNavInternalError):
        b.charge(2, "closing", A.MOVE_FORWARD)
    b.charge(2, "last_step", A.STOP)
    assert b.total == sum(b.owners.values()) == 3 and not b.remaining()
    with pytest.raises(ObjNavInternalError):
        b.check(3)


def test_capture_fence_ignores_height_and_keeps_raw_archive():
    from sparx_agency.core.planning.object_search.frontier_views.tests.rig import pose, record
    state = EpisodeState(500, active_floor=0)
    history = FloorHistory(state, VisualMultiFloorSettings(mode="shadow"))
    records = {}
    for i, kind in enumerate(("stable", "flight", "retreat", "handoff", "stable")):
        r = record(i, pose(0, 0))
        records[r.name] = r
        history.tag(r, kind, True)
    assert [r.step for r in history.admissible(records).values()] == [0, 4]
    state.visit_epoch += 1
    assert not history.admissible(records) and len(records) == 5


def test_measured_reversal_reserve():
    b = ActionBudget(EpisodeState(50))
    assert b.retreat_reserve([(0, 0, 0), (1.5, 0, 1), (1.5, 1.5, 2)]) == 30
    assert not b.can_advance(49) and ActionBudget(EpisodeState(51)).can_advance(49)


def test_settings_survive_replacement_without_changing_old_locks():
    assert "visual_multifloor" not in asdict(RPTSettings())
    s = RPTSettings(allow_stair_traversal=True, visual_multifloor={"mode": "active"},
                    segmentation=True, target_closing={"method": "ascent"})
    assert replace(s, seed=17).visual_multifloor.configuration()["mode"] == "active"
    with pytest.raises(ValueError):
        replace(s, allow_stair_traversal=False)
    with pytest.raises(ValueError):
        RPTSettings(allow_stair_traversal=True).validate_frontier_method()


@pytest.mark.parametrize("options", [
    {"allow_return": 1}, {"max_floors": 4}, {"max_new_switches": 3}, {"max_returns": 2},
    {"scheduler": {"min_search": 201}}, {"estimator": {"short_window": 90}},
    {"estimator": {"range_m": float("nan")}}, {"cost": {"flight_factor": float("inf")}},
    {"cost": {"flight_actions": 35.1}}, {"cost": {"look_actions": -1}},
    {"inspection": {"box_fraction": .9}}, {"priors": "ascent_both", "strategy": "geometric"},
    {"recovery": {"retreat_actions": 81}}, {"floor_id": 0},
])
def test_bad_treatments(options):
    with pytest.raises((ValueError, TypeError)):
        VisualMultiFloorSettings(mode="active", **options)


def test_step_attribution_flicker_backoff_and_zero_blocks():
    world = Plan().free(-1, -1, 1, 1).world()
    mask = np.zeros_like(world.grid, bool)
    p = FloorProgress(EpisodeState(500), FloorState(0, 0))
    for step in range(64):
        mask[100, 99 + min(step, 2)] = True
        mask[100, 99] = step != 3
        snap = PlanningSnapshot(step, 0, step, 0, (0, 0), 0, world, world, mask, mask,
                                np.zeros_like(mask, float), step)
        gain = p.observe(snap, step == 0, mask)
        assert gain == p.observe(snap, True, mask)
        assert gain == pytest.approx(.01 if step in (1, 2) else 0.)
        owner = ("target_closing", "glance", "inspection")[step] if step < 3 else "search"
        p.charge(step, owner, A.LOOK_DOWN)
        p.charge(step, owner, A.LOOK_DOWN)
    assert p.floor.local_actions == 64 and p.floor.search_actions == 62
    assert p.floor.gain_history == pytest.approx([.01] + [0.] * 60)
    assert p.snapshot()["Y20"] == p.snapshot()["Y60"] == 0
    assert p.snapshot()["Yall"] == pytest.approx(.01 / 61)
    assert p.episode.samples == pytest.approx([.0005, 0.])
    assert p.snapshot()["stalled"] and len(p.floor.answered) == 1 and not p.last_answered
    other = FloorProgress(p.episode, FloorState(1, 2.7, visit_epoch=1))
    assert other.observe(snap, True) is None
    assert other.observe(replace(snap, floor_id=1, epoch=1), True) == 0.
    assert not other.floor.search_actions and other.snapshot()["Y20"] is None
    assert other.observe(replace(snap, floor_id=1, epoch=1, step=64, observed=None), True) is None
