"""A simple radio between drones: per-sender byte budget, random loss, fixed latency.

Every drone hears every other; nobody hears itself. Time is the caller's clock in
seconds, so the same model runs under ROS time, sim time or a test.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import heapq
import math
import random
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from sparx_agency.core.planning.exploration.fleet.codec import MESSAGE_TYPES


@dataclass(frozen=True)
class RadioSettings:
    bytes_per_s: float = 50_000.0
    burst_bytes: float = 100_000.0
    loss_probability: float = 0.0
    latency_s: float = 0.05
    seed: int = 0
    withheld_types: Tuple[str, ...] = ()   # never transmitted: what a leaner protocol would drop

    def __post_init__(self):
        if not (math.isfinite(self.bytes_per_s) and self.bytes_per_s > 0):
            raise ValueError("bytes_per_s must be positive and finite")
        if not (math.isfinite(self.burst_bytes) and self.burst_bytes > 0):
            raise ValueError("burst_bytes must be positive and finite")
        if not 0.0 <= self.loss_probability < 1.0:
            raise ValueError("loss_probability must be in [0, 1)")
        if not (math.isfinite(self.latency_s) and self.latency_s >= 0):
            raise ValueError("latency_s must be non-negative and finite")
        unknown = set(self.withheld_types) - set(MESSAGE_TYPES)
        if unknown:
            raise ValueError("withheld_types has unknown message types %s" % sorted(unknown))


@dataclass
class LinkStats:
    sent_bytes: int = 0
    sent_messages: int = 0
    throttled_messages: int = 0
    withheld_messages: int = 0
    lost_deliveries: int = 0
    delivered_bytes: int = 0
    by_type: Dict[str, int] = field(default_factory=lambda: defaultdict(int))


class Radio:
    """Token bucket per sender: a message over budget is dropped, never queued, so
    stale data does not pile up behind a burst."""

    def __init__(self, members: Iterable[str], settings: RadioSettings = RadioSettings(),
                 record: Optional[Callable[..., None]] = None):
        """record(**event), if given, hears every send with its payload and fate, and every delivery by id."""
        self.members = tuple(members)
        self._record = record
        if len(set(self.members)) != len(self.members) or not self.members:
            raise ValueError("members must be unique and non-empty: %r" % (self.members,))
        self.settings = settings
        self.stats = {member: LinkStats() for member in self.members}
        self._tokens = {member: settings.burst_bytes for member in self.members}
        self._last = {member: None for member in self.members}
        self._random = random.Random(settings.seed)
        self._queue: List[Tuple[float, int, str, str, int]] = []
        self._order = 0
        self._message_id = 0

    def send(self, sender: str, payload: str, kind: str, now_s: float) -> bool:
        """True if the message went on the air; peers may still lose it."""
        if sender not in self.stats:
            raise KeyError("Unknown radio member %r" % sender)
        self._message_id += 1
        size = len(payload.encode("utf-8"))
        fate, lost = self._transmit(sender, payload, kind, size, now_s)
        if self._record is not None:
            self._record(t=now_s, event="send", id=self._message_id, sender=sender, kind=kind, bytes=size,
                         fate=fate, lost_to=lost, payload=payload)
        return fate == "sent"

    def _transmit(self, sender: str, payload: str, kind: str, size: int, now_s: float) -> Tuple[str, List[str]]:
        stats = self.stats[sender]
        if kind in self.settings.withheld_types:
            stats.withheld_messages += 1
            return "withheld", []
        self._refill(sender, now_s)
        if size > self._tokens[sender]:
            stats.throttled_messages += 1
            return "throttled", []
        self._tokens[sender] -= size
        stats.sent_bytes += size
        stats.sent_messages += 1
        stats.by_type[kind] += size
        lost = []
        for receiver in self.members:
            if receiver == sender:
                continue
            if self._random.random() < self.settings.loss_probability:
                stats.lost_deliveries += 1
                lost.append(receiver)
                continue
            self._order += 1
            heapq.heappush(self._queue,
                           (now_s + self.settings.latency_s, self._order, receiver, payload, self._message_id))
            stats.delivered_bytes += size
        return "sent", lost

    def deliver(self, now_s: float) -> List[Tuple[str, str]]:
        """(receiver, payload) for everything whose latency has elapsed, in send order."""
        ready = []
        while self._queue and self._queue[0][0] <= now_s:
            _, _, receiver, payload, message_id = heapq.heappop(self._queue)
            ready.append((receiver, payload))
            if self._record is not None:
                self._record(t=now_s, event="deliver", id=message_id, receiver=receiver)
        return ready

    def _refill(self, sender: str, now_s: float) -> None:
        last = self._last[sender]
        if last is not None and now_s > last:
            self._tokens[sender] = min(self.settings.burst_bytes,
                                       self._tokens[sender] + (now_s - last) * self.settings.bytes_per_s)
        self._last[sender] = now_s if last is None else max(last, now_s)
