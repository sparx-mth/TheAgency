"""Optional bounded comparison modifiers. Only injected train statistics and observed adjacency."""
from __future__ import annotations

from itertools import permutations
from typing import Protocol
import zlib

import numpy as np

from sparx_agency.core.planning.object_search.interfaces import RECOVERABLE_SEGMENTER_CAUSES
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError

ROOMS = ("bathroom", "bedroom", "dining_room", "garage", "hall", "kitchen", "laundry_room", "living_room",
         "office", "rec_room")


def category_key(name):
    key = name.lower().strip().replace("_", " ")
    return {"sofa": "couch", "tv monitor": "tv"}.get(key, key)


def embeddings(current, elevations, edges, neighbors, direction, *, counts=(2, 3)):
    """Enumerate all placements. Parallel proposals in a signed direction share the adjacent rank."""
    floors = sorted(elevations, key=lambda i: (elevations[i], i))
    result = set()
    if current not in floors:
        return result
    for n in counts:
        for ranks in permutations(range(1, n + 1), len(floors)):
            if tuple(sorted(ranks)) != ranks:
                continue
            assignment = dict(zip(floors, ranks))
            if any(assignment[b] - assignment[a] != sign for a, b, sign, _ in edges):
                continue
            if any(not 1 <= assignment[a] + sign <= n or dest is not None and assignment[a] + sign != assignment[dest]
                   for a, sign, dest in neighbors):
                continue
            source = assignment[current]
            target = source + direction
            if 1 <= target <= n and target not in ranks:
                result.add((n, source, target))
    return result


def floor_multiplier(rows, placements):
    if len(placements) != 1:
        return 1., "ambiguous_rank"
    n, source, destination = next(iter(placements))
    row = rows.get(n)
    if not row or len(row) != n or row[source-1] is None or row[destination-1] is None:
        return 1., "missing_train_row"
    return min(1.25, max(.75, 1 + .5 * (row[destination-1] - row[source-1]))), "applied"


def room_multiplier(row, top5, mapping):
    room = next((mapping[c] for c in top5 if mapping.get(c) in ROOMS), top5[0] if top5 else None)
    if not row or not sum(row.values()):
        return 1., "missing_object"
    if room not in ROOMS:
        return 1., "unclassified"
    return min(1.25, max(.75, 1 + .5 * (row.get(room, 0.) - .1))), room


class FloorPriorProvider(Protocol):
    def floor(self, portal, history, neighbors) -> float:
        """Multiplier for the fresh destination only."""

    def room(self, bid) -> float:
        """Multiplier for a group's semantic weight only."""


class NoPriors:
    events = ()

    def floor(self, portal, history, neighbors):
        return 1.

    def room(self, bid):
        return 1.


class AscentPriors:
    def __init__(self, tables, target, classifier=None):
        key = category_key(target)
        self.floor_row = tables.get("floor", {}).get(key, {})
        rows = tables.get("room", {})
        self.room_row = rows.get(key) or (rows.get("sofa") if key == "couch" else None)
        self.mapping = tables.get("mapping", {})
        self.classifier = classifier
        self.events, self.captures, self.cache = [], {}, {}

    def remember(self, tag, rgb, normalized):
        if self.classifier is not None and tag.eligible and tag.kind == "stable":
            # Retain only for the explicit room arm. Do not classify JPEGs or a later frame's depth.
            self.captures[tag.name] = (tag.step, normalized.shape, zlib.compress(rgb.tobytes(), 1),
                                       zlib.compress(normalized.tobytes(), 1))

    def floor(self, portal, history, neighbors):
        poses = embeddings(portal.floor_id, {i: f.elevation_m for i, f in history.floors.items()},
                           history.edges, neighbors, portal.direction)
        factor, reason = floor_multiplier(self.floor_row, poses)
        self.events.append(dict(type="floor", portal=portal.id, factor=factor, reason=reason, embeddings=sorted(poses)))
        return factor

    def room(self, bid):
        name = max((n for n in bid.frame_names if n in self.captures), key=lambda n: self.captures[n][0], default=None)
        if name is None or not self.room_row:
            factor, reason = 1., "missing_capture" if name is None else "missing_object"
        else:
            if name not in self.cache:
                step, shape, rgb, depth = self.captures[name]
                try:
                    top5 = self.classifier.classify_scene(step, np.frombuffer(zlib.decompress(rgb), np.uint8).reshape(*shape, 3),
                                                         np.frombuffer(zlib.decompress(depth), np.float32).reshape(shape))
                except (ObjNavInternalError, OSError, ValueError) as exc:
                    if isinstance(exc, ObjNavInternalError) and not isinstance(exc.__cause__, RECOVERABLE_SEGMENTER_CAUSES):
                        raise
                    top5 = ()
                self.cache[name] = top5
            factor, reason = room_multiplier(self.room_row, self.cache[name], self.mapping)
        self.events.append(dict(type="room", bid=bid.node_id, frame=name, factor=factor, reason=reason,
                                top5=self.cache.get(name)))
        return factor
