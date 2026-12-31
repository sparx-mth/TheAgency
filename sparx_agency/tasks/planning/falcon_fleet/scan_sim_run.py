"""Fly a search campaign in the headless scan simulator; writes run folders search_report reads as it reads Sphera's.

CLI:  python -m sparx_agency.tasks.planning.falcon_fleet.scan_sim_run --scan SCAN.npz --zones ZONES.yaml \
          --config FLEET.yaml --starts BASELINE_DIR --out OUT_DIR [--targets A,B] [--seeds N] [--first-seed K]
          [--prior oracle]
Each target flies N seeds; seed k starts the drones where the baseline's k-th run of that target started
(jittered by the seed), so the two campaigns compare run for run.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence

import yaml

from sparx_agency.core.planning.exploration.fleet.codec import kind_of
from sparx_agency.core.planning.exploration.fleet.explorer import VelocityCommand
from sparx_agency.core.planning.exploration.fleet.own_map import BodyPose
from sparx_agency.core.planning.exploration.fleet.search_prior import PriorSettings
from sparx_agency.core.planning.exploration.fleet.radio import Radio
from sparx_agency.robots.ROBOTICAN import scan_depth
from sparx_agency.robots.ROBOTICAN.fleet_shim import pinhole_from_calib
from sparx_agency.tasks.planning.falcon_fleet import config as fleet_config
from sparx_agency.tasks.planning.falcon_fleet.metrics import MetricsLog
from sparx_agency.tasks.planning.falcon_fleet.scan_sightings import LandmarkWatch
from sparx_agency.tasks.planning.falcon_fleet.scan_sim import CONTACT_RADIUS_M, DroneResponse, LaggedDrone, ScanWorld
from sparx_agency.tasks.planning.falcon_fleet.search_runs import load_campaign
from sparx_agency.tasks.planning.falcon_fleet.sphera_zones import ZoneObject, load_zones, with_target

CALIB_YAML = os.path.join(os.path.dirname(__file__), "..", "..", "..", "robots", "ROBOTICAN", "config",
                          "camera_rooster_sphera_fleet_540_360.yaml")


@dataclass(frozen=True)
class SimSettings:
    duration_s: float = 600.0
    takeoff_s: float = 4.1   # first log sample to flying, measured on the 28.12 logs
    control_hz: float = 10.0
    record_period_s: float = 2.0
    spawn_jitter_m: float = 0.2
    spawn_yaw_jitter_rad: float = 0.2
    sharing: bool = True


class SimDrone:
    """One drone as falcon_fleet_node runs it: depth at the config's rate, sighting, tick, logs."""

    def __init__(self, drone_id: str, start: BodyPose, cfg, world: ScanWorld, response: DroneResponse,
                 run_dir: str, settings: SimSettings, landmarks: Sequence[ZoneObject] = ()):
        self.cfg, self.world, self.run_dir = cfg, world, run_dir
        self.record_period_s = settings.record_period_s
        self.explorer = cfg.build_explorer(drone_id, settings.sharing)
        self.body = LaggedDrone(start, response)
        self.sighting = world.sighting(cfg, drone_id)
        self.landmarks = LandmarkWatch(world.scan, landmarks, cfg, drone_id)
        self.metrics = MetricsLog(os.path.join(run_dir, "drone_%s.jsonl" % drone_id))
        self.stuck_metrics = MetricsLog(os.path.join(run_dir, "stuck_%s.jsonl" % drone_id))
        self.landmark_metrics = MetricsLog(os.path.join(run_dir, "landmarks_%s.jsonl" % drone_id))
        self.travel_m = 0.0
        self.command = VelocityCommand()
        self.found_written = False
        self._next = {"depth": 0.0, "record": 0.0}
        self._stuck_written = 0

    def step(self, now: float, dt: float, flying: bool, radio: Radio) -> None:
        self.command = VelocityCommand()
        if flying:
            self._fly(now, dt, radio)
        if self.explorer.found and not self.found_written:
            self._write_found(now)
        if now >= self._next["record"]:
            self._next["record"] = now + self.record_period_s
            self._record(now, flying)

    def _fly(self, now: float, dt: float, radio: Radio) -> None:
        e, pose = self.explorer, self.body.pose
        if now >= self._next["depth"]:
            self._next["depth"] = now + 1.0 / self.cfg.depth.rate_hz
            e.on_depth(self.world.depth(pose), pose, self.world.intrinsics, self.cfg.depth.min_range_m,
                       self.cfg.depth.max_range_m)
        camera = self.world.camera_position(pose)
        if not e.found and self.sighting.sees(camera, pose.yaw):
            t = self.sighting.target
            e.report_detection(t.label, t.x, t.y, t.z, 1.0, now)
        self._report_landmarks(camera, pose.yaw, now)
        self.command, outgoing = e.tick(pose, now, dt)
        for payload in outgoing:
            radio.send(e.id, payload, kind_of(payload), now)
        for record in e.stuck_log[self._stuck_written:]:
            self.stuck_metrics.write(drone=e.id, **record)
        self._stuck_written = len(e.stuck_log)
        self.travel_m += self.body.apply(self.command, dt, self.world)

    def _report_landmarks(self, camera, yaw: float, now: float) -> None:
        """Each landmark once per drone: the fleet hears it as a Detection, as the prior expects."""
        for landmark, t in self.landmarks.newly_seen(camera, yaw):
            self.explorer.report_detection(t.label, t.x, t.y, t.z, 1.0, now)
            self.landmark_metrics.write(t=round(now, 2), drone=self.explorer.id, name=landmark.name,
                                        type=landmark.type, at=[round(camera[0], 2), round(camera[1], 2)])

    def _write_found(self, now: float) -> None:
        fused = self.explorer.state.detections.found(self.cfg.search.label, min_confidence=0.0)[0]
        with open(os.path.join(self.run_dir, "search_%s.json" % self.explorer.id), "w") as f:
            json.dump({"t": round(now, 2), "drone": self.explorer.id, "seen_by": sorted(fused.seen_by),
                       "at": [round(fused.x, 2), round(fused.y, 2)], "travel_m": round(self.travel_m, 2)}, f)
        self.found_written = True

    def _record(self, now: float, flying: bool) -> None:
        """The fields falcon_fleet_node._record writes that the reports read."""
        e, body, c = self.explorer, self.body.pose, self.command
        cell_m2 = self.cfg.map.resolution_m ** 2
        own = 0 if e.own_map.world is None else int((e.own_map.world.grid != -1).sum())
        target = None if e.target is None else [round(e.target.xy[0], 2), round(e.target.xy[1], 2), e.target.source]
        self.metrics.write(t=round(now, 2), drone=e.id, mode=e.mode, travel_m=round(self.travel_m, 2),
                           own_known_m2=own * cell_m2,
                           merged_known_m2=int((e.state.grid.merged().grid != -1).sum()) * cell_m2,
                           pose=[round(body.x, 2), round(body.y, 2), round(body.z, 2), round(body.yaw, 3)],
                           target=target, cmd=[round(v, 2) for v in (c.vx, c.vy, c.vz, c.wz)],
                           stuck_events=e.stuck_events, flight_state=1 if flying else 0)


def run_search(raw_cfg: dict, world: ScanWorld, starts: Dict[str, BodyPose], run_dir: str,
               settings: SimSettings, response: DroneResponse, landmarks: Sequence[ZoneObject] = ()) -> bool:
    """One run to the find or duration_s; True when found."""
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(raw_cfg, f)
    cfg = fleet_config.parse(raw_cfg)
    drones = {d: SimDrone(d, starts[d], cfg, world, response, run_dir, settings, landmarks) for d in cfg.drones}
    traffic = MetricsLog(os.path.join(run_dir, "radio_traffic.jsonl"))
    radio = Radio(list(drones), cfg.radio, record=traffic.write)
    dt = 1.0 / settings.control_hz
    for tick in range(int(round(settings.duration_s / dt)) + 1):
        now = tick * dt
        for receiver, payload in radio.deliver(now):
            drones[receiver].explorer.receive(payload)
        for drone in drones.values():
            drone.step(now, dt, now >= settings.takeoff_s, radio)
        if all(d.found_written for d in drones.values()):
            break
    return any(d.found_written for d in drones.values())


def sim_config(raw: dict, seed: int) -> dict:
    """Every pixel of a 1/4-scale render is what Sphera's full frame at stride 4 gave the map."""
    raw = copy.deepcopy(raw)
    raw["map"]["stride"] = 1
    raw.setdefault("radio", {})["seed"] = seed
    return raw


def jittered_starts(baseline_poses: Dict[str, List[float]], world: ScanWorld, z: float, rng: random.Random,
                    settings: SimSettings) -> Dict[str, BodyPose]:
    starts = {}
    for drone, (x, y, _, yaw) in baseline_poses.items():
        for _ in range(100):
            j = settings.spawn_jitter_m
            pose = BodyPose(x + rng.uniform(-j, j), y + rng.uniform(-j, j), z,
                            yaw + rng.uniform(-settings.spawn_yaw_jitter_rad, settings.spawn_yaw_jitter_rad))
            if world.free(pose.x, pose.y, z):
                starts[drone] = pose
                break
        else:
            raise ValueError("no free start within %.1f m of %s's baseline start" % (settings.spawn_jitter_m, drone))
    return starts


def baseline_starts(baseline_dir: str) -> Dict[str, List[Dict[str, List[float]]]]:
    """Per target, the first logged pose of every drone in each baseline run, in queue order."""
    runs, _ = load_campaign(baseline_dir)
    starts: Dict[str, List[Dict[str, List[float]]]] = {}
    for run in runs:
        starts.setdefault(run.target, []).append({d: s[0]["pose"] for d, s in run.samples.items()})
    return starts


def campaign(args, settings: SimSettings, response: DroneResponse) -> None:
    with open(args.config) as f:
        base_raw = yaml.safe_load(f)
    zones = load_zones(args.zones)
    starts = baseline_starts(args.starts)
    targets = args.targets.split(",") if args.targets else sorted(starts)
    cfg = fleet_config.parse(sim_config(with_target(base_raw, zones, targets[0]), 0))
    with open(CALIB_YAML) as f:
        world = ScanWorld(scan_depth.load_packed_scan(args.scan), pinhole_from_calib(yaml.safe_load(f)), cfg,
                          contact_radius_m=args.contact_radius)
    os.makedirs(os.path.join(args.out, "logs"), exist_ok=True)
    oracle = args.prior == "oracle"
    landmarks = [z for z in zones if z.target is None] if oracle else []
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        for target in targets:
            poses = starts[target][seed % len(starts[target])]
            raw = sim_config(with_target(base_raw, zones, target, prior=oracle), seed)
            if oracle:
                raw["search"].update(prior_discount=args.prior_discount, prior_radius_m=args.prior_radius)
            run_id = "%s_s%02d" % (target, seed)
            began = time.time()
            found = run_search(raw, world, jittered_starts(poses, world, cfg.explorer.flight_altitude_m,
                                                           random.Random(seed), settings),
                               os.path.join(args.out, "logs", run_id), settings, response, landmarks)
            with open(os.path.join(args.out, "logs", run_id, "target.txt"), "w") as f:
                f.write(target + "\n")
            with open(os.path.join(args.out, "progress.txt"), "a") as f:
                f.write("sim %.0fs done  s%02d_%s -> %s %s\n" % (time.time() - began, seed + 1, target, run_id,
                                                                  "found" if found else "not found"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("scan", "zones", "config", "starts", "out"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--targets", default="")
    parser.add_argument("--seeds", type=int, default=1, help="how many seeds, from --first-seed on")
    parser.add_argument("--first-seed", type=int, default=0,
                        help="split one target's seeds across processes, or resume a campaign cut short")
    parser.add_argument("--duration", type=float, default=SimSettings.duration_s)
    parser.add_argument("--prior", choices=("none", "oracle"), default="none",
                        help="oracle: the target zone's landmark types steer relocation once any drone sees one")
    parser.add_argument("--prior-discount", type=float, default=PriorSettings.discount)
    parser.add_argument("--prior-radius", type=float, default=PriorSettings.radius_m)
    parser.add_argument("--lag", type=float, default=DroneResponse.translation_lag_s)
    parser.add_argument("--yaw-lag", type=float, default=DroneResponse.yaw_lag_s)
    parser.add_argument("--contact-radius", type=float, default=CONTACT_RADIUS_M,
                        help="how close the body's centre gets to the scan's geometry, m")
    args = parser.parse_args()
    campaign(args, SimSettings(duration_s=args.duration),
             DroneResponse(translation_lag_s=args.lag, yaw_lag_s=args.yaw_lag))


if __name__ == "__main__":
    main()
