import json
import math
import os
import shlex

import pytest
import yaml

from sparx_agency.tasks.planning.falcon_fleet.config import parse
from sparx_agency.tasks.planning.falcon_fleet.sphera_zones import (
    ZoneObject, landmark_types, load_zones, parse_zones, spawn_commands, spawn_request, with_target)

CONFIG_DIR = os.path.join(os.path.dirname(__file__), "..", "config")
ZONES = os.path.join(CONFIG_DIR, "sphera_town_3_zones.yaml")
STREETS = os.path.join(CONFIG_DIR, "fleet_sphera_town_3_streets_search_lean.yaml")


def test_sphera_pose_is_the_bridge_pose_turned_half_a_turn():
    x, y, yaw = ZoneObject("Jeep_1", "Jeep", (26.0, -5.0), yaw=0.5).sphera_pose()
    assert (x, y) == (-26.0, 5.0)
    assert yaw == pytest.approx(0.5 - math.pi)


def test_people_spawn_without_reacting_or_firing():
    options = ZoneObject("Target_1", "Enemy", (0.0, 0.0), preset="Enemy2").spawn_options()
    assert options["reactive_ai"] == {"type": 0} and options["spawn_projectiles"] is False
    assert options["preset"] == "Enemy2"
    assert "reactive_ai" not in ZoneObject("Crate_1", "StaticObject_WoodenCrate", (0.0, 0.0)).spawn_options()


def test_spawn_request_carries_the_options_as_a_json_string():
    request = spawn_request(ZoneObject("Van_1", "Van", (1.0, 2.0), segmentation_id=7))
    options_literal = request.split("options: ", 1)[1][:-1]
    assert json.loads(json.loads(options_literal))["segmentation_id"] == 7
    assert "frame_id: Van_1" in request and "x: -1.000, y: -2.000" in request


def test_spawn_commands_skip_objects_already_in_the_scenario_and_survive_the_shell():
    objects = [ZoneObject("Toilet_1", "StaticObject_Interior", (0.0, 0.0), spawn=False),
               ZoneObject("Target_1", "Citizen", (3.0, 4.0), preset="Casual 2")]
    lines = spawn_commands(objects, "user1")
    assert len(lines) == 1
    words = shlex.split(lines[0])
    assert "/sphera/user1/destroy" in words and "/sphera/user1/spawn" in words
    assert any(w.startswith("{type: Citizen") and "Casual 2" in w for w in words)


@pytest.mark.parametrize("entries, message", [
    ([{"name": "A", "type": "Van", "xy": [0, 0], "target": {"label": "van", "z": 1.0}}], "radius_m"),
    ([{"name": "A", "type": "Van", "xy": [0, 0]}, {"name": "A", "type": "Van", "xy": [1, 1]}], "names"),
    ([{"name": "A", "type": "Van", "xy": [0, 0], "segmentation_id": 3},
      {"name": "B", "type": "Van", "xy": [1, 1], "segmentation_id": 3}], "segmentation"),
    ([{"name": "A", "type": "Van", "xy": [0, 0, 0]}], "xy"),
])
def test_bad_zone_files_are_refused(entries, message):
    with pytest.raises(ValueError, match=message):
        parse_zones({"objects": entries})


def test_with_target_hunts_the_named_object_at_its_centre():
    with open(STREETS) as f:
        raw = yaml.safe_load(f)
    config = parse(with_target(raw, load_zones(ZONES), "Target_Enemy"))
    assert config.search.label == "armed man"
    assert config.search.target == (-28.0, 26.0, 0.9)
    assert config.search.radius_m == 0.55
    assert config.search.max_range_m == 6.0


def test_with_target_refuses_an_object_that_is_not_a_target():
    with open(STREETS) as f:
        raw = yaml.safe_load(f)
    with pytest.raises(ValueError, match="not a target"):
        with_target(raw, load_zones(ZONES), "Zone_Van")


def test_every_target_lies_inside_the_streets_explore_box():
    with open(STREETS) as f:
        x0, y0, x1, y1 = parse(yaml.safe_load(f)).map.explore_box
    targets = [o for o in load_zones(ZONES) if o.target]
    assert len(targets) == 5
    assert all(x0 < o.xy[0] < x1 and y0 < o.xy[1] < y1 for o in targets)


def test_the_oracle_prior_names_the_landmark_types_of_the_target_zone():
    objects = load_zones(ZONES)
    by_name = {o.name: o for o in objects}
    assert landmark_types(objects, by_name["Target_Citizen"]) == ["Truck", "Van"]
    assert landmark_types(objects, by_name["Target_Enemy"]) == ["StaticObject_WoodenCrate"]
    assert landmark_types(objects, by_name["Toilet_2_2"]) == []
    with open(STREETS) as f:
        config = parse(with_target(yaml.safe_load(f), objects, "Target_Soldier", prior=True))
    assert config.search.prior().labels == ("Jeep", "SA22")


def test_a_decoy_shares_its_types_with_a_real_zone():
    objects = load_zones(ZONES)
    decoy_types = {o.type for o in objects if o.zone == "E"}
    assert decoy_types == {"StaticObject_WoodenCrate", "Jeep"}


def test_the_cli_writes_the_prior_only_when_asked(tmp_path):
    import subprocess
    import sys
    for flag, expected in (([], None), (["--prior"], ["Jeep", "SA22"])):
        out = tmp_path / ("prior.yaml" if flag else "plain.yaml")
        subprocess.run([sys.executable, "-m", "sparx_agency.tasks.planning.falcon_fleet.sphera_zones", ZONES,
                        "--with-target", os.path.join(CONFIG_DIR, "fleet_sphera_town_3_streets_search_lean.yaml"),
                        "Target_Soldier", str(out)] + flag, check=True)
        assert yaml.safe_load(out.read_text())["search"].get("prior_labels") == expected
