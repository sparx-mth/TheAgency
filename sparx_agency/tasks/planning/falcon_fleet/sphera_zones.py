"""Search zones for a Sphera world: the objects to spawn before a run, and which of them a run hunts.

  python -m sparx_agency.tasks.planning.falcon_fleet.sphera_zones ZONES --spawn-commands
  python -m sparx_agency.tasks.planning.falcon_fleet.sphera_zones ZONES --with-target CONFIG NAME OUT [--prior]

--spawn-commands prints one bash line per object: destroy any copy left from the last run, then spawn it
through /sphera/<operator>/spawn. --with-target writes CONFIG with a `search` section for object NAME;
--prior adds the target zone's landmark types to it, for the oracle prior.
"""
from __future__ import annotations

import argparse
import json
import math
import shlex
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import yaml

from sparx_agency.tasks.planning.falcon_fleet.config import parse

SPAWN_SERVICE = "/sphera/%s/spawn"
DESTROY_SERVICE = "/sphera/%s/destroy"
SPAWN_TYPE = "sphera_common_interfaces/srv/SpawnActor"
DESTROY_TYPE = "sphera_common_interfaces/srv/DestroyActor"
# People otherwise react to the drones and may fire at them.
PEOPLE_OPTIONS = {"reactive_ai": {"type": 0}, "spawn_projectiles": False}
PEOPLE_TYPES = {"Soldier", "Enemy", "Citizen"}


@dataclass(frozen=True)
class ZoneTarget:
    label: str
    z: float          # the object's centre above the floor, m
    radius_m: float   # half the object's width


@dataclass(frozen=True)
class ZoneObject:
    name: str
    type: str
    xy: Tuple[float, float]   # GT bridge frame, m
    yaw: float = 0.0          # GT bridge frame, rad
    preset: Optional[str] = None
    segmentation_id: Optional[int] = None
    spawn: bool = True
    target: Optional[ZoneTarget] = None
    zone: Optional[str] = None   # the landmark cluster on the street to a target; E is a decoy
    options: Dict = field(default_factory=dict)

    def sphera_pose(self) -> Tuple[float, float, float]:
        """Sphera state frame: the bridge frame turned half a turn."""
        return -self.xy[0], -self.xy[1], math.atan2(math.sin(self.yaw + math.pi), math.cos(self.yaw + math.pi))

    def spawn_options(self) -> Dict:
        options = {"possess_on_spawn": False, "snap_to_ground_on_spawn": True}
        if self.segmentation_id is not None:
            options["segmentation_id"] = self.segmentation_id
        if self.preset:
            options["preset"] = self.preset
        if self.type in PEOPLE_TYPES:
            options.update(PEOPLE_OPTIONS)
        options.update(self.options)
        return options


def parse_zones(raw: dict) -> List[ZoneObject]:
    objects = []
    for entry in raw["objects"]:
        entry = dict(entry)
        target = entry.pop("target", None)
        xy = tuple(float(v) for v in entry.pop("xy"))
        if len(xy) != 2:
            raise ValueError("%s xy must be [x, y]" % entry.get("name"))
        if target is not None and set(target) != {"label", "z", "radius_m"}:
            raise ValueError("%s target needs exactly label, z and radius_m" % entry.get("name"))
        zone_target = ZoneTarget(str(target["label"]), float(target["z"]), float(target["radius_m"])) if target else None
        objects.append(ZoneObject(xy=xy, target=zone_target, **entry))
    names = [o.name for o in objects]
    if len(set(names)) != len(names):
        raise ValueError("zone object names must be unique")
    ids = [o.segmentation_id for o in objects if o.segmentation_id is not None]
    if len(set(ids)) != len(ids):
        raise ValueError("segmentation ids must be unique: one per object")
    return objects


def load_zones(path: str) -> List[ZoneObject]:
    with open(path) as f:
        return parse_zones(yaml.safe_load(f))


def spawn_request(obj: ZoneObject) -> str:
    x, y, yaw = obj.sphera_pose()
    return ("{type: %s, transform: {header: {frame_id: %s}, location: {x: %.3f, y: %.3f, z: 0.0}, "
            "rotation: {yaw: %.4f}, scale: {x: 1.0, y: 1.0, z: 1.0}}, options: %s}"
            % (obj.type, obj.name, x, y, yaw, json.dumps(json.dumps(obj.spawn_options()))))


def spawn_commands(objects: List[ZoneObject], operator: str) -> List[str]:
    lines = []
    for obj in (o for o in objects if o.spawn):
        destroy = "{name: %s}" % obj.name
        lines.append("ros2 service call %s %s %s >/dev/null 2>&1; ros2 service call %s %s %s"
                     % (DESTROY_SERVICE % operator, DESTROY_TYPE, shlex.quote(destroy),
                        SPAWN_SERVICE % operator, SPAWN_TYPE, shlex.quote(spawn_request(obj))))
    return lines


def landmark_types(objects: List[ZoneObject], target: ZoneObject) -> List[str]:
    """The types of the landmarks in the target's zone: what an oracle prior says points to it."""
    if target.zone is None:
        return []
    return sorted({o.type for o in objects if o.zone == target.zone and o.target is None})


def with_target(raw_config: dict, objects: List[ZoneObject], name: str, prior: bool = False) -> dict:
    """A copy of the config hunting object `name`; the search range stays the config's camera range.
    prior: also name the target zone's landmark types, for the oracle prior."""
    matches = [o for o in objects if o.name == name]
    if not matches or matches[0].target is None:
        raise ValueError("%r is not a target; targets: %s" % (name, [o.name for o in objects if o.target]))
    obj = matches[0]
    search = dict(raw_config.get("search") or {})
    search.update(label=obj.target.label, target=[obj.xy[0], obj.xy[1], obj.target.z], radius_m=obj.target.radius_m)
    if prior:
        search["prior_labels"] = landmark_types(objects, obj)
    search.setdefault("max_range_m", float((raw_config.get("capabilities") or {}).get("camera_range_m", 6.0)))
    updated = dict(raw_config, search=search)
    parse(updated)
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("zones")
    parser.add_argument("--operator", default="user1")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--spawn-commands", action="store_true")
    group.add_argument("--with-target", nargs=3, metavar=("CONFIG", "NAME", "OUT"))
    parser.add_argument("--prior", action="store_true")
    args = parser.parse_args()
    if args.prior and not args.with_target:
        parser.error("--prior goes with --with-target")
    objects = load_zones(args.zones)
    if args.spawn_commands:
        print("\n".join(spawn_commands(objects, args.operator)))
        return
    config, name, out = args.with_target
    with open(config) as f:
        raw = yaml.safe_load(f)
    with open(out, "w") as f:
        yaml.safe_dump(with_target(raw, objects, name, prior=args.prior), f, sort_keys=False)


if __name__ == "__main__":
    main()
