"""Ground-truth sightings through a Voxel Mapper scan, shared by falcon_fleet_node and the headless simulator.

The target is seen within the search range up to its surface; a landmark of the oracle prior is seen farther,
because RGB, not the depth range, decides whether a vehicle is recognisable. Positions in the GT bridge frame.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

from sparx_agency.core.planning.exploration.fleet.gt_sighting import GtSighting, SearchTarget
from sparx_agency.core.planning.exploration.fleet.search_prior import landmark_label
from sparx_agency.robots.ROBOTICAN import scan_depth
from sparx_agency.tasks.planning.falcon_fleet.config import FleetConfig
from sparx_agency.tasks.planning.falcon_fleet.sphera_zones import ZoneObject

LANDMARK_RANGE_M = 15.0
LANDMARK_CENTRE_Z_M = 1.0
LANDMARK_MARGIN_M = 3.0   # a vehicle's own voxels would block the line to its centre


def scan_sighting(scan: scan_depth.VoxelScan, target: SearchTarget, hfov_rad: float, min_range_m: float,
                  max_range_m: float, margin_m: float) -> GtSighting:
    def line_clear(camera, point) -> bool:
        start = scan_depth.bridge_to_scan(*camera, 0.0)[:3]
        end = scan_depth.bridge_to_scan(*point, 0.0)[:3]
        return scan_depth.segment_clear(scan, start, end, margin_m)

    return GtSighting(target, hfov_rad, min_range_m, max_range_m, line_clear)


def target_sighting(scan: scan_depth.VoxelScan, cfg: FleetConfig, drone_id: str) -> GtSighting:
    """The line stops at the target's surface plus one voxel: past it, the target's own voxels would block it."""
    s = cfg.search
    return scan_sighting(scan, s.search_target(), cfg.capabilities_for(drone_id).camera_hfov_rad,
                         s.min_range_m, s.max_range_m, s.radius_m + scan.voxel_m)


def landmark_sighting(scan: scan_depth.VoxelScan, landmark: ZoneObject, cfg: FleetConfig,
                      drone_id: str) -> GtSighting:
    target = SearchTarget(landmark_label(landmark.type), landmark.xy[0], landmark.xy[1], LANDMARK_CENTRE_Z_M)
    return scan_sighting(scan, target, cfg.capabilities_for(drone_id).camera_hfov_rad, 0.5, LANDMARK_RANGE_M,
                         LANDMARK_MARGIN_M)


class LandmarkWatch:
    """The zone objects of the prior's types that one drone looks for; each is reported once."""

    def __init__(self, scan: scan_depth.VoxelScan, objects: Sequence[ZoneObject], cfg: FleetConfig,
                 drone_id: str):
        wanted = set(cfg.search.prior_labels) if cfg.search else set()
        self._watched = [(o, landmark_sighting(scan, o, cfg, drone_id))
                         for o in objects if o.target is None and o.type in wanted]
        self._reported = set()

    def __len__(self) -> int:
        return len(self._watched)

    def newly_seen(self, camera, yaw: float) -> List[Tuple[ZoneObject, SearchTarget]]:
        seen = []
        for landmark, sighting in self._watched:
            if landmark.name not in self._reported and sighting.sees(camera, yaw):
                self._reported.add(landmark.name)
                seen.append((landmark, sighting.target))
        return seen
