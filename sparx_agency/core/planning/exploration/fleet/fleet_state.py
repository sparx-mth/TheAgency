"""Everything one drone knows about the fleet, fed by a single `ingest`."""
from __future__ import annotations

from typing import Dict, Set

from sparx_agency.core.planning.exploration.fleet.claims import ClaimBoard
from sparx_agency.core.planning.exploration.fleet.detections import DetectionBoard
from sparx_agency.core.planning.exploration.fleet.grid_merge import SharedGrid
from sparx_agency.core.planning.exploration.fleet.messages import (
    Capabilities, Detection, FailedViewpoint, GridPatch, Intent, PoseReport, RegionDone, Status)


class FleetState:

    def __init__(self, own_id: str, grid: SharedGrid, claims: ClaimBoard, detections: DetectionBoard):
        if claims.own_id != own_id:
            raise ValueError("ClaimBoard belongs to %r, not %r" % (claims.own_id, own_id))
        self.own_id = own_id
        self.grid = grid
        self.claims = claims
        self.detections = detections
        self.capabilities: Dict[str, Capabilities] = {}
        self.poses: Dict[str, PoseReport] = {}
        self.statuses: Dict[str, Status] = {}
        self.regions_done: Dict[str, Set[str]] = {}

    def ingest(self, message) -> None:
        if isinstance(message, GridPatch):
            self.grid.apply(message)
        elif isinstance(message, Intent):
            self.claims.record_intent(message)
        elif isinstance(message, FailedViewpoint):
            self.claims.record_failure(message)
        elif isinstance(message, Detection):
            self.detections.add(message)
        elif isinstance(message, PoseReport):
            self._keep_latest(self.poses, message)
        elif isinstance(message, Status):
            self._keep_latest(self.statuses, message)
        elif isinstance(message, Capabilities):
            self.capabilities[message.drone_id] = message
        elif isinstance(message, RegionDone):
            self.regions_done.setdefault(message.region_id, set()).add(message.drone_id)
        else:
            raise TypeError("Unknown fleet message %r" % type(message).__name__)

    def region_done(self, region_id: str) -> bool:
        return bool(self.regions_done.get(region_id))

    def peers(self) -> Set[str]:
        known = set(self.capabilities) | set(self.poses) | set(self.statuses)
        return known - {self.own_id}

    @staticmethod
    def _keep_latest(table, message) -> None:
        latest = table.get(message.drone_id)
        if latest is None or message.stamp_s >= latest.stamp_s:
            table[message.drone_id] = message
