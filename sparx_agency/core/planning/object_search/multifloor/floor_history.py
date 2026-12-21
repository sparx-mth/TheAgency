"""Episode-local floor identity and evidence admissibility, independent of archive retention."""
from __future__ import annotations

from .records import FloorState, FloorStatus, FrameTag


class FloorHistory:
    def __init__(self, state, settings):
        self.state, self.settings = state, settings
        self.frames = {}
        self.floors = {}
        self.visits, self.edges = [], []
        self.previous = None
        self.frozen = {}

    def tag(self, record, kind, answered):
        s = self.state
        eligible = s.active_floor is not None and kind in ("stable", "approach", "inspection")
        tag = FrameTag(record.step, record.name, s.active_floor, s.visit_epoch, kind, eligible, answered)
        if self.frames.setdefault(record.name, tag) != tag:
            raise ValueError("capture cannot be reassigned to another phase or visit")
        return tag

    def admissible(self, records):
        s = self.state
        return {name: records[name] for name, tag in self.frames.items()
                if tag.eligible and tag.epoch == s.visit_epoch and tag.floor_id == s.active_floor and name in records}

    def bind(self, floor, height, step):
        s = self.state
        old = self.floors.get(floor)
        s.active_floor = floor
        s.visit_epoch += 1
        current = FloorState(floor, height, FloorStatus.ACTIVE, step, visit_epoch=s.visit_epoch)
        if old is not None:
            current.ever_inspected = old.ever_inspected
            current.answered = old.answered
            current.groups = old.groups
            current.attempts = list(old.attempts)
            current.portal_ids = set(old.portal_ids)
        self.floors[floor] = current
        self.visits.append(current)
        s.confirmed_count = len(self.floors)
        return current

    def permits_new(self, portal):
        s = self.state
        return (portal.floor_id == s.active_floor and not s.returns_used and portal.destination is None
                and s.confirmed_count < self.settings.max_floors and s.new_switches < self.settings.max_new_switches
                and portal.direction in (-1, 1) and s.last_new_direction in (None, portal.direction)
                and not any((a == s.active_floor and b in s.closed and sign == portal.direction)
                            or (b == s.active_floor and a in s.closed and -sign == portal.direction)
                            for a, b, sign, _ in self.edges))

    def permits_return(self, portal):
        s = self.state
        return (self.settings.allow_return and s.returns_used < self.settings.max_returns
                and self.previous is not None and self.previous in s.closed
                and portal.floor_id == s.active_floor and portal.destination == self.previous
                and (self.previous, s.active_floor, -portal.direction, portal.edge_id) in self.edges)

    def arrive(self, transaction, edge, height, step, snapshot, estimate):
        s = self.state
        source, destination = transaction.source_id, transaction.destination_id
        if source != s.active_floor or destination is None or source == destination:
            raise ValueError("inconsistent floor handoff")
        if transaction.kind == "new":
            if destination in self.floors or len(self.floors) >= self.settings.max_floors:
                raise ValueError("not a new storey")
            s.new_switches += 1
            s.last_new_direction = transaction.direction
            self.edges.append((source, destination, transaction.direction, edge.id))
        elif transaction.kind != "return" or destination != self.previous or s.returns_used != 1:
            raise ValueError("unapproved return")
        old = self.floors[source]
        old.status, old.departure_snapshot = FloorStatus.ABANDONED, snapshot
        self.frozen[source] = (snapshot, estimate)
        s.closed.add(source)
        s.closed.discard(destination)
        self.previous = source
        return self.bind(destination, height, step)
