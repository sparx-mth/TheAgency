"""Emitted-action and measured gain fixtures."""
from dataclasses import asdict, replace

import pytest

from sparx_agency.core.planning.object_search.multifloor.action_budget import ActionBudget
from sparx_agency.core.planning.object_search.multifloor.records import EpisodeState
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
