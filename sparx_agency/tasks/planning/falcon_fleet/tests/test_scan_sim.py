import math
import os

import numpy as np
import pytest
import yaml

from sparx_agency.core.planning.exploration.fleet.explorer import VelocityCommand
from sparx_agency.core.planning.exploration.fleet.own_map import BodyPose
from sparx_agency.robots.ROBOTICAN import scan_depth
from sparx_agency.robots.ROBOTICAN.fleet_shim import pinhole_from_calib
from sparx_agency.tasks.planning.falcon_fleet import config as fleet_config
from sparx_agency.tasks.planning.falcon_fleet.scan_sim import DroneResponse, LaggedDrone, ScanWorld
from sparx_agency.tasks.planning.falcon_fleet.scan_sim_run import CALIB_YAML, SimSettings, run_search, sim_config
from sparx_agency.tasks.planning.falcon_fleet.search_report import report
from sparx_agency.tasks.planning.falcon_fleet.sphera_zones import ZoneObject, load_zones, with_target

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "..", "config", "fleet_sphera_town_3_streets_search_lean.yaml")
ZONES = os.path.join(HERE, "..", "config", "sphera_town_3_zones.yaml")
VOXEL = 0.1
CORNER = (-10.0, -10.0, 0.0)   # scan frame; the bridge frame is x and y negated


def box_world(wall_bridge_x=None):
    """20 x 20 x 4 m: a floor, and optionally a full-height wall at one bridge-frame x."""
    occupied = np.zeros((40, 200, 200), bool)
    occupied[0] = True
    if wall_bridge_x is not None:
        column = int((-wall_bridge_x - CORNER[0]) / VOXEL)
        occupied[:, :, column] = True
    return scan_depth.from_occupancy(occupied, CORNER, VOXEL)


def raw_config(target="Target_Crew"):
    with open(CONFIG) as f:
        raw = yaml.safe_load(f)
    return sim_config(with_target(raw, load_zones(ZONES), target), seed=0)


def world_for(scan, raw):
    with open(CALIB_YAML) as f:
        return ScanWorld(scan, pinhole_from_calib(yaml.safe_load(f)), fleet_config.parse(raw))


def test_a_packed_scan_loads_back_unchanged(tmp_path):
    scan = box_world(wall_bridge_x=3.0)
    path = str(tmp_path / "scan.npz")
    np.savez_compressed(path, occupied_bits=np.packbits(scan.occupied), shape=np.array(scan.occupied.shape),
                        corner=np.asarray(scan.corner), voxel_m=scan.voxel_m)
    loaded = scan_depth.load_packed_scan(path)
    assert np.array_equal(loaded.occupied, scan.occupied)
    assert loaded.corner == CORNER and loaded.voxel_m == VOXEL


def test_depth_meets_a_wall_ahead_at_its_distance():
    world = world_for(box_world(wall_bridge_x=3.0), raw_config())
    depth = world.depth(BodyPose(0.0, 0.0, 1.4, 0.0))
    centre = depth[world.camera.height // 2 - 5, world.camera.width // 2]
    assert centre == pytest.approx(3.0 - world.forward_m, abs=0.15)


def test_a_body_grazes_a_wall_closer_than_the_planner_standoff_but_not_into_it():
    world = world_for(box_world(wall_bridge_x=3.0), raw_config())
    assert world.free(0.0, 0.0, 1.4)
    assert world.free(2.8, 0.0, 1.4)   # 0.2 m off: inside the planner's 0.3 m standoff, as Roosters fly
    assert not world.free(2.97, 0.0, 1.4)
    assert not world.free(50.0, 0.0, 1.4)   # outside the scan


def test_a_wall_hides_the_target():
    raw = raw_config()
    raw["search"]["target"] = [5.0, 0.0, 0.9]
    cfg = fleet_config.parse(raw)
    open_sight = world_for(box_world(), raw).sighting(cfg, "R1")
    walled_sight = world_for(box_world(wall_bridge_x=3.0), raw).sighting(cfg, "R1")
    assert open_sight.sees((0.2, 0.0, 1.4), 0.0)
    assert not walled_sight.sees((0.2, 0.0, 1.4), 0.0)


def test_the_drone_lags_toward_its_command_and_stops_at_a_wall():
    world = world_for(box_world(wall_bridge_x=3.0), raw_config())
    drone = LaggedDrone(BodyPose(0.0, 0.0, 1.4, 0.0), DroneResponse(translation_lag_s=0.5, speed_gain=1.0))
    drone.apply(VelocityCommand(vx=0.4), 0.1, world)
    assert 0.0 < drone.vx < 0.4
    for _ in range(200):
        drone.apply(VelocityCommand(vx=0.4), 0.1, world)
    assert drone.pose.x < 3.0 - world.contact_radius_m + VOXEL and drone.vx == 0.0


def test_the_yaw_reaches_the_commanded_rate_after_its_lag():
    world = world_for(box_world(), raw_config())
    drone = LaggedDrone(BodyPose(0.0, 0.0, 1.4, 0.0), DroneResponse(yaw_lag_s=0.5, yaw_rate_gain=1.0))
    for _ in range(30):
        drone.apply(VelocityCommand(wz=0.8), 0.1, world)
    assert drone.wz == pytest.approx(0.8, abs=0.01)


def test_a_run_that_sees_its_target_writes_what_search_report_reads(tmp_path):
    raw = raw_config()
    raw["search"]["target"] = [3.0, 0.0, 0.9]
    world = world_for(box_world(), raw)
    starts = {"R1": BodyPose(0.0, 0.0, 1.41, 0.0), "R2": BodyPose(0.0, 2.0, 1.41, math.pi),
              "R3": BodyPose(0.0, -2.0, 1.41, math.pi)}
    run_dir = tmp_path / "logs" / "Target_Crew_s00"
    found = run_search(raw, world, starts, str(run_dir), SimSettings(duration_s=8.0, takeoff_s=0.5),
                       DroneResponse())
    assert found
    (run_dir / "target.txt").write_text("Target_Crew\n")
    (tmp_path / "progress.txt").write_text("sim 1s done  s01_Target_Crew -> Target_Crew_s00 found\n")
    result = report(str(tmp_path), ZONES)
    assert result["targets"]["Target_Crew"]["found"] == 1
    assert result["runs"][0]["seen_by"] == ["R1"]


def test_a_landmark_in_view_is_reported_once(tmp_path):
    raw = raw_config()
    raw["search"]["target"] = [-8.0, 8.0, 0.9]   # out of sight: the run ends on time, not on a find
    raw["search"]["prior_labels"] = ["Van"]
    world = world_for(box_world(), raw)
    van = ZoneObject("Zone_Van", "Van", (6.0, 0.0), zone="D")
    starts = {"R1": BodyPose(0.0, 0.0, 1.41, 0.0), "R2": BodyPose(0.0, 2.0, 1.41, math.pi),
              "R3": BodyPose(0.0, -2.0, 1.41, math.pi)}
    run_dir = tmp_path / "run"
    found = run_search(raw, world, starts, str(run_dir), SimSettings(duration_s=3.0, takeoff_s=0.5),
                       DroneResponse(), landmarks=[van])
    assert not found
    reports = (run_dir / "landmarks_R1.jsonl").read_text().splitlines()
    assert len(reports) == 1 and "Zone_Van" in reports[0]
