"""Recent ground-truth poses, looked up at a depth image's own stamp.

Depth renders on the CPU and arrives late (3-4 Hz, ~0.9 MB a frame over UDP), so
pairing it with the latest odometry places it where the drone is now, not where
it was when the image was taken.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import deque
import math
from typing import Deque, Optional, Tuple

from sparx_agency.core.common.types import normalize_angle
from sparx_agency.core.planning.exploration.fleet.own_map import BodyPose


class PoseHistory:

    def __init__(self, horizon_s: float = 3.0, max_gap_s: float = 0.1):
        if horizon_s <= 0 or max_gap_s <= 0:
            raise ValueError("horizon_s and max_gap_s must be positive")
        self.horizon_s = horizon_s
        self.max_gap_s = max_gap_s
        self._samples: Deque[Tuple[float, BodyPose]] = deque()

    def add(self, stamp_s: float, pose: BodyPose) -> None:
        if self._samples and stamp_s <= self._samples[-1][0]:
            if stamp_s < self._samples[-1][0] - self.horizon_s:
                self._samples.clear()   # sim clock restarted
            else:
                return                  # duplicate or reordered sample
        self._samples.append((stamp_s, pose))
        while self._samples and self._samples[-1][0] - self._samples[0][0] > self.horizon_s:
            self._samples.popleft()

    def at(self, stamp_s: float) -> Optional[BodyPose]:
        """Interpolated pose at `stamp_s`; None outside the history or across a gap over max_gap_s."""
        stamps = [s for s, _ in self._samples]
        index = bisect_left(stamps, stamp_s)
        if index < len(stamps) and stamps[index] == stamp_s:
            return self._samples[index][1]
        if index == 0 or index == len(stamps):
            return None
        (t0, a), (t1, b) = self._samples[index - 1], self._samples[index]
        if t1 - t0 > self.max_gap_s:
            return None
        f = (stamp_s - t0) / (t1 - t0)
        return BodyPose(a.x + f * (b.x - a.x), a.y + f * (b.y - a.y), a.z + f * (b.z - a.z),
                        normalize_angle(a.yaw + f * normalize_angle(b.yaw - a.yaw)))
