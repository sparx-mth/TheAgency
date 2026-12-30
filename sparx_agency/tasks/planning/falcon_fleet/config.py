"""Load a fleet YAML into the core settings objects; unknown keys are errors.

CLI for the launcher:  python -m sparx_agency.tasks.planning.falcon_fleet.config CONFIG --sjtu-drones | --ids | --world
For a campaign trial: ... CONFIG --write-with-spawns "d1:x,y,z,yaw;d2:..." OUT
"""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import yaml

from sparx_agency.core.planning.exploration.falcon.params import FalconParams
from sparx_agency.core.planning.exploration.fleet.claims import ClaimSettings
from sparx_agency.core.planning.exploration.fleet.explorer import ExplorerSettings, FleetExplorer
from sparx_agency.core.planning.exploration.fleet.falcon_step import FleetFalconStep
from sparx_agency.core.planning.exploration.fleet.gt_sighting import SearchTarget
from sparx_agency.core.planning.exploration.fleet.messages import Capabilities
from sparx_agency.core.planning.exploration.fleet.own_map import FleetMapSettings, OwnMap
from sparx_agency.core.planning.exploration.fleet.radio import RadioSettings
from sparx_agency.core.planning.exploration.fleet.search_prior import PriorSettings
from sparx_agency.core.planning.planners.astar.params import WeightedAStarParams
from sparx_agency.core.planning.trackers.multi_axis_follower.params import MultiAxisFollowerParams

SECTIONS = {"world", "drones", "capabilities", "map", "depth", "explorer", "falcon", "cost", "follower",
            "claims", "radio", "search"}


@dataclass(frozen=True)
class DepthSettings:
    min_range_m: float = 0.1
    max_range_m: float = 6.0
    rate_hz: float = 5.0

    def __post_init__(self):
        if not 0 < self.min_range_m < self.max_range_m or self.rate_hz <= 0:
            raise ValueError("depth needs 0 < min_range_m < max_range_m and a positive rate_hz")


@dataclass(frozen=True)
class SearchSettings:
    """A search run: one target, seen by ground truth through the world scan, ends with every drone hovering."""
    label: str
    target: Tuple[float, float, float]   # GT bridge frame, m; z is the object's centre
    min_range_m: float = 0.5
    max_range_m: float = 6.0
    radius_m: float = 0.1   # half the object's width
    prior_labels: Tuple[str, ...] = ()   # landmark types that point to the target; empty: no prior
    prior_discount: float = 0.3
    prior_radius_m: float = 10.0

    def __post_init__(self):
        self.prior()
        if len(self.target) != 3:
            raise ValueError("search target must be [x, y, z]")
        SearchTarget(self.label, *self.target)
        if not 0 <= self.min_range_m < self.max_range_m:
            raise ValueError("search needs 0 <= min_range_m < max_range_m")
        if not 0 <= self.radius_m < self.max_range_m:
            raise ValueError("search radius_m must be at least 0 and below max_range_m")

    def search_target(self) -> SearchTarget:
        return SearchTarget(self.label, *self.target)

    def prior(self) -> PriorSettings:
        return PriorSettings(tuple(self.prior_labels), self.prior_discount, self.prior_radius_m)


@dataclass(frozen=True)
class DroneEntry:
    drone_id: str
    spawn: Tuple[float, float, float, float]
    platform: str


@dataclass(frozen=True)
class FleetConfig:
    world: str
    drones: Dict[str, DroneEntry]
    capabilities: dict
    map: FleetMapSettings
    depth: DepthSettings
    explorer: ExplorerSettings
    falcon: FalconParams
    cost: WeightedAStarParams
    follower: MultiAxisFollowerParams
    claims: ClaimSettings
    radio: RadioSettings
    search: Optional[SearchSettings] = None

    def capabilities_for(self, drone_id: str) -> Capabilities:
        entry = self.drones[drone_id]
        return Capabilities(drone_id, entry.platform, **self.capabilities)

    def build_explorer(self, drone_id: str, sharing: bool) -> FleetExplorer:
        if drone_id not in self.drones:
            raise KeyError("drone %r is not in the config (%s)" % (drone_id, ", ".join(self.drones)))
        step = FleetFalconStep(self.falcon, self.cost, self.map.body_radius_m)
        settings = dataclasses.replace(self.explorer, sharing=sharing,
                                       search_label=self.search.label if self.search else "",
                                       prior=self.search.prior() if self.search else PriorSettings())
        return FleetExplorer(self.capabilities_for(drone_id), OwnMap(drone_id, self.map), step, settings,
                             self.follower, self.claims)

    def sjtu_drones(self) -> str:
        """The SJTU_DRONES value bringup_world.sh spawns this fleet from."""
        return ";".join("%s:%s" % (name, ",".join("%g" % v for v in entry.spawn))
                        for name, entry in self.drones.items())


def _section(cls, values):
    values = dict(values or {})
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError("%s has no settings %s" % (cls.__name__, sorted(unknown)))
    for name, value in values.items():
        if isinstance(value, list):
            values[name] = tuple(value)
    return cls(**values)


def _drones(raw) -> Dict[str, DroneEntry]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError("drones must map at least one name to {spawn, platform}")
    drones = {}
    for name, entry in raw.items():
        spawn = tuple(float(v) for v in entry["spawn"])
        if len(spawn) != 4:
            raise ValueError("%s spawn must be [x, y, z, yaw]" % name)
        drones[str(name)] = DroneEntry(str(name), spawn, str(entry["platform"]))
    return drones


def parse(raw: dict) -> FleetConfig:
    unknown = set(raw) - SECTIONS
    if unknown:
        raise ValueError("unknown config sections %s" % sorted(unknown))
    capabilities = dict(raw.get("capabilities") or {})
    Capabilities("check", "check", **capabilities)
    return FleetConfig(
        world=str(raw["world"]), drones=_drones(raw.get("drones")), capabilities=capabilities,
        map=_section(FleetMapSettings, raw.get("map")), depth=_section(DepthSettings, raw.get("depth")),
        explorer=_section(ExplorerSettings, raw.get("explorer")), falcon=_section(FalconParams, raw.get("falcon")),
        cost=_section(WeightedAStarParams, raw.get("cost")),
        follower=_section(MultiAxisFollowerParams, raw.get("follower")),
        claims=_section(ClaimSettings, raw.get("claims")), radio=_section(RadioSettings, raw.get("radio")),
        search=_section(SearchSettings, raw["search"]) if raw.get("search") else None)


def load(path: str) -> FleetConfig:
    with open(path, "r") as f:
        return parse(yaml.safe_load(f))


def with_spawns(raw: dict, spec: str) -> dict:
    """A copy of `raw` whose drones spawn per `spec` (the SJTU_DRONES format); platforms are kept."""
    drones = {}
    for entry in filter(None, (e.strip() for e in spec.split(";"))):
        name, _, pose = entry.partition(":")
        if name not in raw["drones"]:
            raise ValueError("spawn spec names %r, which the config has no drone for" % name)
        drones[name] = dict(raw["drones"][name], spawn=[float(v) for v in pose.split(",")])
    if set(drones) != set(raw["drones"]):
        raise ValueError("spawn spec must place every drone: %s" % sorted(raw["drones"]))
    updated = dict(raw, drones=drones)
    parse(updated)
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sjtu-drones", action="store_true")
    group.add_argument("--ids", action="store_true")
    group.add_argument("--world", action="store_true")
    group.add_argument("--write-with-spawns", nargs=2, metavar=("SPEC", "OUT"))
    args = parser.parse_args()
    if args.write_with_spawns:
        spec, out = args.write_with_spawns
        with open(args.config) as f:
            raw = yaml.safe_load(f)
        with open(out, "w") as f:
            yaml.safe_dump(with_spawns(raw, spec), f, sort_keys=False)
        return
    config = load(args.config)
    if args.sjtu_drones:
        print(config.sjtu_drones())
    elif args.ids:
        print(" ".join(config.drones))
    else:
        print(config.world)


if __name__ == "__main__":
    main()
