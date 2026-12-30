"""Identity of a visual search question: a fixed free/unknown interface, not a moving goal.

Faces encode both the free cell and the direction to its unknown neighbour. Two
boundaries on opposite sides of a wall must not match just because their goals do.
Only the observation grid can establish discovery; the sight/guard overlays cannot.
"""
from dataclasses import dataclass, field, replace
import math

import numpy as np
from scipy.ndimage import binary_dilation

from sparx_agency.core.planning.exploration.spatial_ids import merge_near_seed
from sparx_agency.core.planning.object_search.frontier_views.nodes import FrontierNode, NodeSettings, cluster_order, group_node
from sparx_agency.core.planning.planners.common.grid_geometry_2d import line_of_sight_clear


def _faces(rows, cols, dark):
    h, w = dark.shape
    keys, neighbours = [], []
    for direction, (dy, dx) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
        y, x = rows + dy, cols + dx
        ok = (y >= 0) & (y < h) & (x >= 0) & (x < w)
        ok[ok] &= dark[y[ok], x[ok]]
        keys.append(4 * (rows[ok] * w + cols[ok]) + direction)
        neighbours.append(y[ok] * w + x[ok])
    return np.concatenate(keys), np.unique(np.concatenate(neighbours))


def _strip(adjacent, dark, depth):
    """Four-connected growth in a small crop, never through an obstacle or around a diagonal jamb."""
    h, w = dark.shape
    y, x = np.divmod(adjacent, w)
    y0, x0 = max(0, y.min() - depth), max(0, x.min() - depth)
    roi = dark[y0:min(h, y.max()+depth+1), x0:min(w, x.max()+depth+1)]
    mask = np.zeros_like(roi)
    mask[y-y0, x-x0] = True
    if depth > 1:
        mask = binary_dilation(mask, iterations=depth-1, mask=roi)
    yy, xx = np.nonzero(mask)
    return (yy + y0) * w + xx + x0


def _middle(cluster):
    i = np.argmin((cluster.rows-cluster.rows.mean())**2 + (cluster.cols-cluster.cols.mean())**2)
    return int(cluster.cols[i]), int(cluster.rows[i])


@dataclass
class Track:
    birth: FrontierNode           # its rows/cols also define the evidence denominator
    faces: frozenset
    adjacent: np.ndarray
    strip: np.ndarray
    strip_faces: frozenset
    member_centres: tuple
    born: int
    last_faces: frozenset = frozenset()
    retired: int = -1
    reason: str = ""


@dataclass
class Floor:
    free_since: np.ndarray
    tracks: dict = field(default_factory=dict)
    dead_faces: set = field(default_factory=set)


class AnchoredRegistry:
    def __init__(self, lifecycle, first_id=0, settings=None):
        self.lifecycle = lifecycle
        self.settings = settings or NodeSettings()
        self.next_id = first_id
        self.floors = {}
        self.by_id = {}
        self.retirements = []       # only events from the current update
        self.blocked_cells = set()

    def _retire(self, floor, track, step, why):
        track.retired, track.reason = step, why
        floor.dead_faces.update(track.faces)
        floor.dead_faces.update(track.last_faces)
        self.retirements.append(track)

    @staticmethod
    def _reached(track, world, here, arrival, not_free):
        if math.dist(here, track.birth.anchor_xy) > arrival:
            return False
        a = world.world_to_grid(*here)
        b = world.world_to_grid(*track.birth.anchor_xy)
        return world.in_bounds(*a) and line_of_sight_clear(not_free, *a, *b)

    def _seen_through(self, track, raw, here, not_free):
        """Tolerate isolated unknown pixels, but require a free ray into the *birth* strip.

        The strip was unknown when the ID was born. A clear RGB bearing, a visit near a wall,
        an inflated planning cell, or a sight-overlay vote alone is not a depth observation.
        """
        if math.dist(here, track.birth.anchor_xy) > self.lifecycle.discovery_range_m:
            return False
        share = self.lifecycle.discovered_share
        if (1 - not_free.flat[track.adjacent].mean() < share or
                1 - not_free.flat[track.strip].mean() < share):
            return False
        origin = raw.world_to_grid(*here)
        anchor = raw.world_to_grid(*track.birth.anchor_xy)
        if not raw.in_bounds(*origin) or not line_of_sight_clear(not_free, *origin, *anchor):
            return False
        far = np.setdiff1d(track.strip, track.adjacent, assume_unique=True)
        cells = far if far.size else track.adjacent
        yy, xx = np.divmod(cells[~not_free.flat[cells]], raw.grid.shape[1])
        return any(line_of_sight_clear(not_free, *origin, int(x), int(y)) for x, y in zip(xx, yy))

    def update(self, world, clusters, floor_id, step, here, arrival, *, settled=None, observed=None, distances=None):
        self.retirements, self.blocked_cells = [], set()
        if floor_id not in self.floors:
            self.floors[floor_id] = Floor(np.full(world.grid.shape, -1, dtype=np.int32))
        floor = self.floors[floor_id]
        raw = world if observed is None else observed
        unknown = raw.grid == raw.values.unknown
        free = raw.grid == raw.values.free
        dark = np.logical_and(unknown, world.grid == world.values.unknown)
        if settled is not None:
            dark &= ~settled
        not_free = world.grid != world.values.free
        raw_not_free = ~free if self.lifecycle.softened and raw is not world else not_free
        floor.free_since[~free] = -1
        floor.free_since[free & (floor.free_since < 0)] = step

        for track in floor.tracks.values():
            if track.retired >= 0:
                continue
            if self._reached(track, world, here, arrival, not_free):
                self._retire(floor, track, step, "reached")
            elif (not unknown.flat[track.adjacent].any() and
                  1.0 - unknown.flat[track.strip].mean() >= self.lifecycle.discovered_share):
                self._retire(floor, track, step, "discovered" if free.flat[track.adjacent].any() else "sealed")
            elif self.lifecycle.softened and self._seen_through(track, raw, here, raw_not_free):
                self._retire(floor, track, step, 'discovered')

        # Remove residual cells BEFORE the spatial merge; a successor 30 cm further on is not a banned place.
        parts, w = [], dark.shape[1]
        for cluster in sorted(clusters, key=cluster_order):
            keys, _ = _faces(cluster.rows, cluster.cols, dark)
            live = frozenset(keys) - floor.dead_faces
            if not live:
                self.blocked_cells.add(cluster.cell)
                self.blocked_cells.update(zip(map(int, cluster.cols), map(int, cluster.rows)))
                continue
            if len(live) != len(keys):
                remaining = np.isin(cluster.rows*w + cluster.cols, np.fromiter((k//4 for k in live), dtype=np.int64))
                if not remaining.all():
                    x, y = cluster.cell
                    if not ((cluster.rows[remaining] == y) & (cluster.cols[remaining] == x)).any():
                        self.blocked_cells.add(cluster.cell)
                    self.blocked_cells.update(zip(map(int, cluster.cols[~remaining]), map(int, cluster.rows[~remaining])))
                    cluster = replace(cluster, rows=cluster.rows[remaining], cols=cluster.cols[remaining], size=int(remaining.sum()))
                    cell = _middle(cluster)
                    if distances is not None and not np.isfinite(distances[cell[1], cell[0]]):
                        ds = distances[cluster.rows, cluster.cols]
                        if not np.isfinite(ds).any():
                            continue
                        j = np.argmin(ds)
                        cell = int(cluster.cols[j]), int(cluster.rows[j])
                    cluster = replace(cluster, cell=cell)
            parts.append((cluster, live))

        # Partition by the strongest overlap with a birth edge BEFORE merging by proximity.
        # Thus a new boundary cannot be swallowed by a nearby still-live node either.
        buckets = {}
        for c, faces in parts:
            choices = []
            for i, t in floor.tracks.items():
                if t.retired >= 0:
                    continue
                overlap = faces & t.faces
                tier = 0
                if not overlap:
                    # Boundary advanced by a cell but the original far-side strip is still dark.
                    overlap = faces & t.strip_faces
                    tier = 1
                if overlap:
                    indices = np.fromiter((k//4 for k in overlap), dtype=np.int64)
                    yy, xx = np.divmod(indices, w)
                    d = math.sqrt(min(float(((xx-ax)**2 + (yy-ay)**2).min())
                                      for ax, ay in t.member_centres)) * world.resolution
                    if d <= self.settings.match_m:
                        choices.append((tier, -len(overlap), d, i))
            owner = min(choices)[-1] if choices else None
            buckets.setdefault(owner, []).append(c)

        out = []
        for owner, members in buckets.items():
            ordered = sorted(members, key=cluster_order)
            if self.lifecycle.partition == 'baseline':
                merged = merge_near_seed(ordered, self.settings.merge_m, xy=lambda c: world.grid_to_world(*c.cell))
                groups = [g for g in merged if sum(c.size for c in g) >= self.settings.min_cells]
            else:
                # The paper has already defined membership and its noise floor.
                # Share identity/discovery, not the baseline's second spatial partition.
                groups = [[c] for c in ordered]
            if owner is not None:
                t = floor.tracks[owner]
                anchor_xy = t.birth.anchor_xy
                assert anchor_xy is not None
                groups.sort(key=lambda g: min(math.dist(anchor_xy, world.grid_to_world(*_middle(c))) for c in g))
            for j, group in enumerate(groups):
                if owner is not None and j == 0:
                    t = floor.tracks[owner]
                    n = group_node(world, group, owner, floor_id, anchor_xy=t.birth.anchor_xy, frame_floor=t.birth.frame_floor)
                    gx, gy = t.birth.cell
                    if not not_free[gy, gx] and (distances is None or np.isfinite(distances[gy, gx])):
                        n = replace(n, xy=t.birth.xy, cell=t.birth.cell)
                    elif math.dist(n.xy, t.birth.xy) > self.settings.match_m / 2:
                        continue  # still the same edge, but no nearby safe standing point this action
                    keys, _ = _faces(n.rows, n.cols, dark)
                    t.last_faces = frozenset(keys) & (t.faces | t.strip_faces)
                else:
                    number = self.next_id
                    anchor = world.grid_to_world(*_middle(group[0]))
                    n = group_node(world, group, number, floor_id, anchor_xy=anchor)
                    faces, _ = _faces(n.rows, n.cols, dark)
                    faces = np.array([k for k in faces if k not in floor.dead_faces], dtype=np.int64)
                    shifts = np.asarray((-w, w, -1, 1))[faces % 4]
                    depth = max(1, int(math.ceil(self.lifecycle.strip_m / world.resolution)))
                    # Measure the opening AT its fixed anchor. A wall-length flank still touching
                    # unknown six metres away proves nothing about discovery at this threshold.
                    member_centres = tuple(map(_middle, group))
                    ax, ay = member_centres[0]
                    yy, xx = np.divmod(faces // 4, w)
                    rr = (xx-ax)**2 + (yy-ay)**2
                    core = rr <= max(float(rr.min()), (max(self.lifecycle.strip_m, world.resolution)/world.resolution)**2)
                    adj = np.unique((faces//4 + shifts)[core])
                    strip = _strip(adj, dark, depth)
                    # The birth member's free-space timestamp is a causal lower bound. Also fence nearby
                    # successors revealed on reaching an edge, even if they had been mapped earlier.
                    centres = [world.grid_to_world(*_middle(c)) for c in group]
                    cutoff = max(0, max(int(floor.free_since[y, x]) for x, y in map(_middle, group)))
                    for old in floor.tracks.values():
                        if old.retired >= 0 and any(math.dist(a, old.birth.anchor_xy) <= self.settings.merge_m for a in centres):
                            cutoff = max(cutoff, old.retired)
                    n = replace(n, frame_floor=cutoff)
                    # Only forward displacements of the SAME face orientation, never a nearby parallel doorway.
                    strip_faces = set()
                    for offset in range(1, depth):
                        shifted = faces + 4 * offset * shifts
                        ok = np.isin(shifted // 4, strip) & np.isin(shifted // 4 + shifts, strip)
                        strip_faces.update(shifted[ok])
                    t = Track(n, frozenset(faces), adj, strip, frozenset(strip_faces), member_centres, step)
                    floor.tracks[number] = self.by_id[number] = t
                    self.next_id += 1
                    if self._reached(t, world, here, arrival, not_free):
                        self._retire(floor, t, step, "reached")
                        self.blocked_cells.update(n.goal_cells)
                        continue
                out.append(n)
        return out




