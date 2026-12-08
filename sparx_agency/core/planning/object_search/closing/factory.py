"""Select legacy, PIGEON or ASCENT target closing without changing the search loop.

``TargetClosingSettings.method`` names it. ``legacy`` (the default) is
``target_closing.TargetClosing``, unchanged -- the ablation every PIGEON
result is read against. ``pigeon`` is ``pigeon_closing.PigeonClosing``. Both
answer the same calls of the policy (``observe``, ``plan``, ``note_action``,
``note_blocked``, ``interrupt_for_spawn``, ``diagnostics``; ``active``,
``phase``, ``failure``), so nothing else in the policy knows which one it
holds.

The implementation is imported when it is built: a legacy run never loads
the port.

Python 3.8 syntax, standard library only.
"""
from __future__ import annotations

from sparx_agency.core.planning.object_search.closing.pigeon_settings import LEGACY, METHODS, PIGEON


def build_closing(policy, *, target_only: bool = False):
    """The closing ``policy.settings.target_closing.method`` names, for the episode ``policy`` was just reset to.

    Args:
        policy: The search policy, after its map, perception and target are in place.
        target_only: The policy runs no room loop (the visual frontier policy): the closing owns the target alone.

    Raises:
        ValueError: An unknown method, or a method whose requirements the policy does not meet.
    """
    method = policy.settings.target_closing.method
    if method == LEGACY:
        from sparx_agency.core.planning.object_search.closing.target_closing import TargetClosing
        return TargetClosing(policy, target_only=target_only)
    if method == PIGEON:
        from sparx_agency.core.planning.object_search.closing.pigeon_closing import PigeonClosing
        return PigeonClosing(policy, target_only=target_only)
    if method == "ascent":
        from sparx_agency.core.planning.object_search.closing.ascent_closing import AscentClosing
        return AscentClosing(policy, target_only=target_only)
    raise ValueError("target_closing.method must be one of %s, got %r" % (", ".join(METHODS), method))
