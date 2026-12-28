"""Stable imports for observed-only object search policies."""
from ..settings import RPTSettings
from .observed_search_policy import _ObservedSearchPolicy as _ObservedSearchPolicy
from .rpt_search_policy import RPTSearchPolicy

__all__ = ["RPTSearchPolicy", "RPTSettings"]


def __getattr__(name):
    if name == "LegacyRoomSearchPolicy":
        from ..rooms.legacy_policy import LegacyRoomSearchPolicy
        return LegacyRoomSearchPolicy
    raise AttributeError(name)
