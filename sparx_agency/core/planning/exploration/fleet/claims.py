"""Who is flying where, and which viewpoints peers already gave up on."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

from sparx_agency.core.planning.exploration.fleet.messages import FailedViewpoint, Intent

Point = Tuple[float, float]


@dataclass(frozen=True)
class ClaimSettings:
    claim_radius_m: float = 1.0
    intent_ttl_s: float = 20.0
    failure_ttl_s: float = 120.0

    def __post_init__(self):
        for name in ("claim_radius_m", "intent_ttl_s", "failure_ttl_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError("%s must be positive and finite" % name)


class ClaimBoard:
    """Peer intents expire, so a drone that went silent stops blocking an area."""

    def __init__(self, own_id: str, settings: Optional[ClaimSettings] = None):
        self.own_id = own_id
        self.settings = settings or ClaimSettings()
        self._intents: Dict[str, Intent] = {}
        self._failures: List[FailedViewpoint] = []

    def record_intent(self, intent: Intent) -> None:
        latest = self._intents.get(intent.drone_id)
        if latest is None or intent.stamp_s >= latest.stamp_s:
            self._intents[intent.drone_id] = intent

    def record_failure(self, failure: FailedViewpoint) -> None:
        self._failures.append(failure)

    def peer_intents(self, now_s: float) -> List[Intent]:
        horizon = now_s - self.settings.intent_ttl_s
        return [i for i in self._intents.values() if i.drone_id != self.own_id and i.stamp_s >= horizon]

    def claimed(self, now_s: float) -> List[Tuple[Point, float]]:
        """((x, y), radius_m) per live peer target, in the form FalconPlanner takes."""
        return [((i.x, i.y), self.settings.claim_radius_m) for i in self.peer_intents(now_s)]

    def peer_rejected(self, now_s: float) -> List[Tuple[Point, float]]:
        horizon = now_s - self.settings.failure_ttl_s
        self._failures = [f for f in self._failures if f.stamp_s >= horizon]
        return [((f.x, f.y), f.yaw) for f in self._failures if f.drone_id != self.own_id]

    def must_yield(self, own: Intent, now_s: float) -> bool:
        """True when a peer claimed the same spot first; ties go to the smaller drone_id."""
        for peer in self.peer_intents(now_s):
            close = math.dist((own.x, own.y), (peer.x, peer.y)) < self.settings.claim_radius_m
            if close and (peer.stamp_s, peer.drone_id) < (own.stamp_s, own.drone_id):
                return True
        return False
