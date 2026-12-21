"""Directional opportunity unions and within-episode low/central/high yield scenarios."""
from __future__ import annotations

from dataclasses import replace
import math
from statistics import median

from sparx_agency.core.planning.environment import OccupancyGrid2D
from sparx_agency.core.planning.exploration.view_gain import UnknownView, ViewCone
from sparx_agency.core.planning.object_search.exploration.frontier_gaps import OFFSETS, probe_gap, unknown_heading
from sparx_agency.core.planning.object_search.world_model.sightlines import cone_observed
from sparx_agency.core.planning.planners.common.grid_geometry_2d import line_of_sight_clear
from .action_budget import angle, ceil
from .floor_progress import indices, quantiles
from .records import FloorEstimate, Opportunity
from .settings import EstimatorSettings


def fresh_gain(rate, samples, horizon):
    if rate is None or samples < 2:
        return None
    limit = min(200, max(40, 20 * samples))
    return rate * (min(max(0, horizon), limit) + .5 * min(max(0, horizon - limit), limit))


def diversity(groups):
    sectors = [0.] * 8
    for g in groups:
        sectors[g.sector] += g.unique_m2
    total = sum(sectors)
    if total <= 0:
        return 0., 0., 0., tuple(sectors)
    count = total ** 2 / sum(g.unique_m2 ** 2 for g in groups)
    centre = tuple(sum(g.unique_m2 * g.anchor_xy[i] for g in groups) / total for i in (0, 1))
    spread = math.sqrt(sum(g.unique_m2 * math.dist(centre, g.anchor_xy) ** 2 for g in groups) / total)
    entropy = -sum(v / total * math.log(v / total) for v in sectors if v) / math.log(8.)
    return count, spread, entropy, tuple(sectors)


def _iou(a, b):
    common = len(a & b)
    return common / (len(a) + len(b) - common) if common else 0.


def _directions(world, bid):
    heading = unknown_heading(world, bid.cell)
    if heading is not None:
        return (heading,)
    offsets = []
    for cell in sorted(bid.member_indices):
        y, x = divmod(cell, world.width)
        for dx, dy in ((0, 1), (0, -1), (-1, 0), (1, 0)):
            if world.in_bounds(x + dx, y + dy) and world.is_unknown(x + dx, y + dy):
                offsets.append((dx, dy))
    if not offsets:
        return ()
    dx, dy = (sum(column) for column in zip(*offsets))
    if not dx and not dy:
        return tuple(sorted({math.atan2(y, x) for x, y in offsets}))
    return (math.atan2(dy, dx),)


class FloorExplorationEstimator:
    def __init__(self, settings=EstimatorSettings(), stride=.25, *, geometric=False):
        self.settings, self.stride, self.geometric = settings, stride, geometric

    def _fans(self, snap, known):
        raw, world = snap.raw_world, snap.guarded_world
        grid = world.grid.copy()
        grid[snap.resolved | ((grid == world.values.unknown) & (raw.grid != raw.values.unknown))] = world.values.occupied
        overlay = OccupancyGrid2D(grid, world.params, values=world.values)
        far, half = min(self.settings.range_m, snap.max_depth_m), math.pi / 4
        rays = UnknownView(overlay, ViewCone(half, far))
        for bid in sorted((b for b in snap.bids if b.admissible and b.d_m is not None),
                          key=lambda b: (b.d_m, b.key, b.cell[1], b.cell[0])):
            if bid.visited or bid.retry_blocked or bid.status in ("retired", "blocked"):
                continue
            headings = _directions(overlay, bid)
            if not headings:
                continue
            u, k = set(), set()
            for h in headings:
                u.update(indices(rays.unknown_in_sector(bid.xy, h, half)))
                k.update(indices(cone_observed(overlay, bid.xy, h, half, 0., far)) & known)
            if u or k:
                yield bid, headings[0], frozenset(u), frozenset(k), probe_gap(overlay, bid.cell)

    def _cluster(self, snap, fans):
        cfg, world = self.settings, snap.guarded_world
        blocked = world.grid != world.values.free
        clusters = []
        for fan in fans:
            bid, h, u = fan[:3]
            for members in clusters:
                seed, heading, union = members[0][:3]
                if (_iou(u, union) >= cfg.overlap_fraction
                        or (not u.isdisjoint(union) and math.dist(seed.xy, bid.xy) <= cfg.group_distance_m
                            and angle(h, heading) <= math.radians(cfg.group_angle_deg) + 1e-9
                            and line_of_sight_clear(blocked, *seed.cell, *bid.cell))):
                    members.append(fan)
                    break
            else:
                clusters.append([fan])
        return clusters

    def _groups(self, snap, progress, known, modifier):
        cfg, prior = self.settings, progress.floor.groups
        used, number = set(), progress.next_group
        latest = dict(progress.episode.scores)
        latest.update({b.node_id: b.raw_p for b in snap.bids if b.source == "visual" and b.raw_p is not None})
        typical = median(latest.values()) if latest else None
        for members in self._cluster(snap, self._fans(snap, known)):
            seed, h = members[0][:2]
            bids = [m[0] for m in members]
            faces = frozenset().union(*(b.birth_faces or b.member_indices for b in bids))
            u = frozenset().union(*(m[2] for m in members))
            k = frozenset().union(*(m[3] for m in members))
            parents = [g for g in prior if faces & g.birth_faces]
            matches = [g for g in parents if g.group_id not in used]
            parent = min(matches, key=lambda g: (-len(faces & g.birth_faces), g.group_id), default=None)
            if not parents:
                matches = [g for g in prior if g.group_id not in used and _iou(g.unknown, u) >= cfg.overlap_fraction]
                parent = min(matches, key=lambda g: (-_iou(g.unknown, u), g.group_id), default=None)
                if parent:
                    parents = [parent]
            group_id = parent.group_id if parent else number
            number += int(parent is None)
            used.add(group_id)
            previous = frozenset().union(*(g.unknown for g in parents))
            fresh = (bool(faces - frozenset().union(*(g.birth_faces for g in parents)))
                     and len(u - previous) * snap.raw_world.resolution ** 2 >= cfg.new_area_m2)
            failures = 0 if fresh else max((g.failures for g in parents), default=0)
            attempts = 0 if fresh and not any(g.birth_faces & faces for g in parents) else max(
                (g.attempts for g in parents), default=0)
            probes = [m[4] for m in members if m[4] is not None]
            scored = [b for b in bids if b.raw_p is not None and b.quality is not None and b.through is not None]
            best = min(scored, key=lambda b: (-b.q, -(b.score_step or 0), b.node_id)) if scored else None
            weight = 1.
            if best and typical is not None and not self.geometric:
                weight = max(.5, min(1.5, 1 + best.q * (best.raw_p - typical)))
                if modifier is not None:
                    weight = max(.5, min(1.5, weight * modifier(best)))
            yield Opportunity(
                group_id, tuple(sorted(b.key for b in bids)), seed.xy, h, int(h % math.tau / (math.pi / 4)), u, k,
                max((v.width_m for v in probes), default=None), max((v.depth_m for v in probes), default=None),
                max((v.deep_rays / len(OFFSETS) for v in probes), default=0.),
                best.quality if best else None, best.through if best else None, best.raw_p if best else None,
                failures, attempts, parent.first_step if parent else snap.step,
                parent.last_gain_step if parent and not fresh else snap.step, weight, 2. ** -min(failures, 4),
                birth_faces=faces, representative=seed.key, semantic_key=best.key if best else None)

    def estimate(self, snap, progress, modifier=None):
        f = progress.floor
        if (not snap.valid or snap.step != snap.inventory_step or snap.step != progress.last_step
                or f.floor_id != snap.floor_id or f.visit_epoch != snap.epoch or snap.observed is None):
            return FloorEstimate(valid=False, invalid_reason=snap.invalid_reason or "invalid_snapshot")
        known = f.mapped - f.inspected
        groups = tuple(self._groups(snap, progress, known, modifier))
        return self.attribute(snap, progress, groups)

    def attribute(self, snap, progress, groups):
        """Fix the stay order first. Attribute every cell once, including shared continuation."""
        f, state = progress.floor, progress.episode
        r2 = snap.raw_world.resolution ** 2
        cfg = self.settings
        y = (quantiles(state.conversions) if len(state.conversions) >= 3 else
             (0., median(state.conversions) if state.conversions else 1., 1.))
        b = quantiles(state.continuations) if len(state.continuations) >= 3 else (0., 0., 1.)
        far = {}
        for g in groups:
            for index in g.unknown:
                far[index] = max(far.get(index, 0.), g.far_share)
        converted = tuple(y[i] * r2 * (len(far) + cfg.continuation_fraction * b[i] * math.fsum(far.values()))
                          for i in range(3))
        mapped, inspected = len(f.mapped) * r2, len(f.inspected) * r2
        sizes = tuple(mapped + a for a in converted)
        coverage = tuple(inspected / size if size else None for size in sizes)
        bids = {bid.key: bid for bid in snap.bids}
        order = {("visual", key): i for i, key in enumerate(snap.ordered_ids)}

        def gains(unknown, known):
            extension = math.fsum(far[x] for x in unknown) * cfg.continuation_fraction
            return tuple(r2 * (len(known) + y[i] * (len(unknown) + b[i] * extension)) for i in range(3))

        def rank(group):
            positions = [order[key] for key in group.member_keys if key in order]
            if positions:
                return (0, min(positions))
            d = bids[group.representative].d_m
            high = gains(group.unknown, group.known_uninspected)[2] * group.semantic_weight * group.progress_weight
            return (1, -high / (ceil(d / self.stride) + 3), d, group.representative)

        taken_u, taken_k, attributed, new = set(), set(), [], []
        for g in sorted(groups, key=rank):
            u, k = g.unknown - taken_u, g.known_uninspected - taken_k
            low, central, high = gains(u, k)
            w = g.semantic_weight * g.progress_weight
            attributed.append(replace(g, unique_m2=central, unique_unknown_m2=len(u) * r2,
                                      low_gain=low * w, gain_eq_m2=central * w, high_gain=high * w))
            if g.last_gain_step == snap.step and high >= cfg.new_area_m2:
                new.append(g.group_id)
            taken_u.update(u)
            taken_k.update(k)
        count, spread, entropy, sectors = diversity(attributed)
        return FloorEstimate(mapped, inspected, converted[1], converted[1] - y[1] * r2 * len(far), sizes[1],
                             sizes[1] - inspected, coverage[1], (sizes[0], sizes[2]), (coverage[2], coverage[0]),
                             snap.raw_count, sum(bid.d_m is not None for bid in snap.bids),
                             sum(bid.admissible for bid in snap.bids), len(attributed), count, spread, entropy, sectors,
                             opportunities=tuple(attributed), unused_m2=len(f.mapped - f.inspected - taken_k) * r2,
                             conversion=y, continuation=b, new_groups=tuple(new),
                             remaining_interval=(sizes[0] - inspected, sizes[2] - inspected), **progress.snapshot())
