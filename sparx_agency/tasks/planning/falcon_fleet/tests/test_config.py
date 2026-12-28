import copy
from pathlib import Path

import pytest
import yaml

from sparx_agency.tasks.planning.falcon_fleet import config as fleet_config

CONFIG = Path(__file__).resolve().parents[1] / "config" / "fleet_sjtu_hospital.yaml"


def raw():
    return yaml.safe_load(CONFIG.read_text())


def test_the_shipped_hospital_config_loads_and_builds_every_drone():
    cfg = fleet_config.load(str(CONFIG))
    assert set(cfg.drones) == {"d1", "d2"}
    for drone_id in cfg.drones:
        brain = cfg.build_explorer(drone_id, sharing=True)
        assert brain.id == drone_id and brain.settings.sharing
    assert not cfg.build_explorer("d1", sharing=False).settings.sharing


def test_the_map_reaches_the_depth_range_past_the_hospital_walls():
    cfg = fleet_config.load(str(CONFIG))
    x0, y0 = cfg.map.origin_xy
    margin = cfg.depth.max_range_m
    assert x0 <= -12.442 - margin and x0 + cfg.map.size_m >= 12.442 + margin
    assert y0 <= -34.942 - margin and y0 + cfg.map.size_m >= 20.942 + margin


def test_sjtu_drones_string_feeds_the_bringup_parser():
    cfg = fleet_config.load(str(CONFIG))
    assert cfg.sjtu_drones() == "d1:1,1,2,0;d2:5,10,2,3.14"


def test_unknown_sections_and_settings_are_refused():
    bad = raw()
    bad["telemetry"] = {}
    with pytest.raises(ValueError, match="unknown config sections"):
        fleet_config.parse(bad)
    bad = raw()
    bad["falcon"]["scope_radius"] = 3.0
    with pytest.raises(ValueError, match="no settings"):
        fleet_config.parse(bad)


def test_bad_values_fail_at_load_not_in_flight():
    bad = raw()
    bad["drones"]["d2"]["spawn"] = [5.0, 10.0, 2.0]
    with pytest.raises(ValueError, match="spawn"):
        fleet_config.parse(bad)
    bad = raw()
    bad["capabilities"]["camera_hfov_rad"] = 4.0
    with pytest.raises(ValueError):
        fleet_config.parse(bad)
    bad = raw()
    bad["depth"]["max_range_m"] = 0.05
    with pytest.raises(ValueError):
        fleet_config.parse(bad)


def test_with_spawns_moves_every_drone_and_keeps_the_rest():
    updated = fleet_config.with_spawns(raw(), "d1:-6,-12,2,1.57;d2:-8,8,2,-1.57")
    cfg = fleet_config.parse(updated)
    assert cfg.drones["d1"].spawn == (-6.0, -12.0, 2.0, 1.57)
    assert cfg.drones["d2"].platform == "sjtu"
    assert cfg.map == fleet_config.parse(raw()).map


def test_with_spawns_must_place_exactly_the_configured_drones():
    with pytest.raises(ValueError, match="every drone"):
        fleet_config.with_spawns(raw(), "d1:0,0,2,0")
    with pytest.raises(ValueError, match="no drone for"):
        fleet_config.with_spawns(raw(), "d1:0,0,2,0;d3:5,5,2,0")


def test_unknown_drone_is_refused():
    with pytest.raises(KeyError, match="d9"):
        fleet_config.load(str(CONFIG)).build_explorer("d9", sharing=True)


def test_a_search_section_names_the_target_every_explorer_stops_on():
    search_config = CONFIG.parent / "fleet_sphera_town_3_box40_search_lean.yaml"
    cfg = fleet_config.load(str(search_config))
    assert cfg.search.search_target().label == "toilet"
    assert cfg.build_explorer("R1", sharing=False).settings.search_label == "toilet"
    assert fleet_config.load(str(CONFIG)).search is None


def test_a_search_target_must_be_three_numbers():
    bad = raw()
    bad["search"] = {"label": "toilet", "target": [1.0, 2.0]}
    with pytest.raises(ValueError):
        fleet_config.parse(bad)
