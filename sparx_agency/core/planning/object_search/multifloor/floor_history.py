"""Episode-local floor identity and evidence admissibility, independent of archive retention."""
from __future__ import annotations

from .records import FrameTag


class FloorHistory:
    def __init__(self, state, settings):
        self.state, self.settings = state, settings
        self.frames = {}
        self.floors = {}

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
