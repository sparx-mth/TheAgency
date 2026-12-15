"""Which viewpoint each suspected object offers, and giving one up.

PIGEON's ``get_suspected_view_positions`` and ``mark_view_inaccessible``
(``pigeon/mapping/fusion_pointcloud_map.py`` lines 770-800 and 1360-1363).
A suspected object is owed a look from elsewhere until it has had five
verifier answers or three of them from a viewpoint walked to. It offers one
viewpoint at a time: the one it last offered while that may still be
visited, otherwise one of its remaining viewpoints drawn at random.

**Dense view sampling.** An object whose viewpoints have all been spent --
visited, walked onto floor that turned out not to be floor, or given up as
unreachable -- before three were visited gets them drawn once more, on 32
rays instead of 8 (``FusionSettings.dense_view_sampling``; upstream's
``--dense_view_sampling``, on by default). The flag is spent whether or not
the second draw finds anything.

numpy only; Python 3.8 syntax.
"""
from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np

from sparx_agency.core.mapping.objects.pointcloud_fusion.tracks import FusedObject


def offered_views(memory, floor_id: Any = None) -> List[Tuple[FusedObject, np.ndarray]]:
    """``(object, viewpoint)`` for every suspected object of ``memory`` still owed a look, one viewpoint each.

    Args:
        memory: The :class:`~sparx_agency.core.mapping.objects.pointcloud_fusion.fusion_map.FusedObjectMap`.
        floor_id: Only objects first seen from this storey; None for all.
    """
    s = memory.settings
    out = []
    for obj in memory.suspected:
        if not memory._on_floor(obj, floor_id) or memory.target not in obj.labels:
            continue
        if (obj.confirmation_count >= s.max_confirmations
                or obj.directional_confirmation_count >= s.max_active_confirmations):
            continue
        open_views = np.flatnonzero(obj.view_pos_valid)
        if (not len(open_views) and obj.visited_view_pos_count < s.max_view_visits and s.dense_view_sampling
                and not obj.dense_view_sampling_attempted):
            obj.dense_view_sampling_attempted = True
            memory._draw_views(obj)
            open_views = np.flatnonzero(obj.view_pos_valid)
        if not len(open_views):
            continue
        index = obj.last_submitted_view_pos
        if index is None or index >= len(obj.view_pos_valid) or not obj.view_pos_valid[index]:
            index = int(memory.rng.choice(open_views))
            obj.last_submitted_view_pos = index
        out.append((obj, obj.view_positions[index].copy()))
    return out


def give_up_views_near(memory, xy) -> None:
    """Give up the viewpoint in force of every suspected object of ``memory`` that lies within reach of ``xy``."""
    point = np.asarray(xy, dtype=np.float64)[:2]
    for obj in memory.suspected:
        index = obj.last_submitted_view_pos
        if (index is not None and index < len(obj.view_positions)
                and np.linalg.norm(obj.view_positions[index] - point) < memory.settings.view_inaccessible_m):
            obj.view_pos_valid[index] = False
