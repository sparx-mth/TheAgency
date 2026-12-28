"""Frontier scoring lifecycle and navigation orchestration."""

from typing import TYPE_CHECKING

from .score_ledger import NodeScore, ScoreLedger
from .settings import LifecycleSettings

if TYPE_CHECKING:
    from .search import FrontierSearch

__all__ = ["FrontierSearch", "LifecycleSettings", "NodeScore", "ScoreLedger"]


def __getattr__(name):
    if name == "FrontierSearch":
        from .search import FrontierSearch

        return FrontierSearch
    raise AttributeError(name)
