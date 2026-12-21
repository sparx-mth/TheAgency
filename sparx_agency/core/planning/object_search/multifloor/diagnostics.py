"""JSON-safe review evidence. Never copy rasters, model objects or images to an episode log."""
from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
import math

import numpy as np

from .settings import VERSION

MASKS = frozenset(("unknown", "known_uninspected", "birth_faces", "member_indices", "component_cells",
                   "support_cells", "measured_cells"))


def scalar(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.generic):
        return scalar(value.item())
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if is_dataclass(value):
        return {f.name: scalar(getattr(value, f.name)) for f in fields(value) if f.name not in MASKS}
    if isinstance(value, dict):
        return {str(k): scalar(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scalar(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return scalar(sorted(value))
    raise TypeError("not scalar visual evidence: %s" % type(value).__name__)


class MultiFloorDiagnostics:
    def __init__(self, coordinator):
        self.owner = coordinator
        self.reviews = []

    def review(self, snap, estimate, context, evaluation, decision, modifiers, next_step):
        data = scalar(decision)
        data.update(schema=VERSION, shadow=not self.owner.active, context=scalar(context),
                    estimate=scalar(estimate), windows=self.owner.progress.windows(),
                    inventory_step=snap.inventory_step, map_revision=snap.map_revision,
                    origin_xy=snap.origin_xy, yaw=snap.yaw, bids=scalar(snap.bids), capped_ids=list(snap.capped_ids),
                    solver=scalar(snap.solver_record), pending_count=snap.pending_count,
                    legs=scalar(evaluation.legs), stay_gain=evaluation.stay, unused_gain=evaluation.unused_gain,
                    priors=scalar(modifiers), next_review=next_step,
                    last_review=self.reviews[-1]["step"] if self.reviews else None,
                    unavailable_reason=estimate.invalid_reason or evaluation.reason,
                    rate_reason=None if estimate.Yall is not None else "no_search_samples",
                    fresh_reason=None if estimate.sample_count >= 2 else "insufficient_fresh_blocks")
        self.reviews.append(data)
