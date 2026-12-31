import math
import os

import numpy as np
import yaml

from sparx_agency.robots.ROBOTICAN import scan_depth
from sparx_agency.tasks.planning.falcon_fleet import config as fleet_config
from sparx_agency.tasks.planning.falcon_fleet.scan_sightings import LandmarkWatch
from sparx_agency.tasks.planning.falcon_fleet.sphera_zones import ZoneObject, ZoneTarget, load_zones, with_target

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "..", "config", "fleet_sphera_town_3_streets_search_lean.yaml")
ZONES = os.path.join(HERE, "..", "config", "sphera_town_3_zones.yaml")
VOXEL = 0.1
CORNER = (-20.0, -20.0, 0.0)   # scan frame; the bridge frame is x and y negated


def open_floor():
    occupied = np.zeros((40, 400, 400), bool)
    occupied[0] = True
    return scan_depth.from_occupancy(occupied, CORNER, VOXEL)


def config_with_prior(labels):
    with open(CONFIG) as f:
        raw = with_target(yaml.safe_load(f), load_zones(ZONES), "Target_Citizen")
    raw["search"]["prior_labels"] = list(labels)
    return fleet_config.parse(raw)


VAN = ZoneObject("Zone_Van", "Van", (10.0, 0.0))
TRUCK = ZoneObject("Zone_Truck", "Truck", (0.0, 10.0))
CITIZEN = ZoneObject("Target_Citizen", "Citizen", (-10.0, 0.0), target=ZoneTarget("civilian", 0.96, 0.3))


def test_a_landmark_of_a_prior_type_is_reported_once_and_others_never():
    watch = LandmarkWatch(open_floor(), [VAN, TRUCK, CITIZEN], config_with_prior(["Van"]), "R1")
    camera = (0.0, 0.0, 1.4)
    assert len(watch) == 1
    assert [(o.name, t.label) for o, t in watch.newly_seen(camera, 0.0)] == [("Zone_Van", "landmark:Van")]
    assert watch.newly_seen(camera, 0.0) == []
    assert LandmarkWatch(open_floor(), [VAN], config_with_prior(["Van"]), "R1").newly_seen(camera, math.pi) == []


def test_a_landmark_beyond_its_range_is_not_seen():
    far_van = ZoneObject("Zone_Van", "Van", (18.0, 0.0))
    watch = LandmarkWatch(open_floor(), [far_van], config_with_prior(["Van"]), "R1")
    assert watch.newly_seen((0.0, 0.0, 1.4), 0.0) == []
    assert len(watch.newly_seen((4.0, 0.0, 1.4), 0.0)) == 1


def test_without_a_prior_nothing_is_watched():
    assert len(LandmarkWatch(open_floor(), [VAN, TRUCK], config_with_prior([]), "R1")) == 0
