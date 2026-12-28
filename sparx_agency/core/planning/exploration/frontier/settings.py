"""Spatial merge and identity thresholds."""
import math
from dataclasses import dataclass
from typing import Protocol

from ..spatial_ids import SpatialIds


class RegistrySettings(Protocol):
    """Read-only geometry inputs; no image or scoring configuration required."""

    @property
    def strip_m(self) -> float: ...

    @property
    def discovered_share(self) -> float: ...

    @property
    def discovery_range_m(self) -> float: ...

    @property
    def softened(self) -> bool: ...

    @property
    def partition(self) -> str: ...


@dataclass(frozen=True)
class NodeSettings:
    """What a frontier node is. Distances in metres.

    Attributes:
        min_cells: Fewest frontier cells a node must hold, merged
            neighbours included: half a metre of boundary at the map's
            resolution, the openings' own floor -- a gap the body cannot
            pass is no way anywhere.
        merge_m: Clusters whose goal points lie within this distance of a
            seed are one node.
        match_m: A node whose seed lies within this distance of a known
            node's keeps that node's id. Must not exceed ``merge_m``: two
            seeds are more than ``merge_m`` apart, so no two nodes of one
            action can then claim one id.

    Raises:
        ValueError: On a value outside its range.
    """

    min_cells: int = 5
    merge_m: float = 1.5
    match_m: float = 1.0

    def __post_init__(self) -> None:
        if type(self.min_cells) is not int or self.min_cells < 1:
            raise ValueError("min_cells must be a positive integer, got %r" % (self.min_cells,))
        for name in ("merge_m", "match_m"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
                raise ValueError("%s must be positive and finite, got %r" % (name, value))
        if self.match_m > self.merge_m:
            raise ValueError("match_m (%r) cannot exceed merge_m (%r): two nodes of one action could claim one id"
                             % (self.match_m, self.merge_m))

    def registry(self) -> SpatialIds:
        """Legacy, last-location registry for one episode, matching at ``match_m``."""
        return SpatialIds(match_m=self.match_m)
