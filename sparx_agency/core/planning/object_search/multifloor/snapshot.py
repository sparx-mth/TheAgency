"""Read the live frontier extraction and cached solve without asking a model or driving a leg."""
from __future__ import annotations

import math
import numpy as np

from sparx_agency.core.planning.environment import OccupancyGrid2D
from sparx_agency.core.planning.objnav.camera_geometry import backproject_depth
from sparx_agency.core.planning.planners.common.grid_geometry_2d import line_of_sight_clear
from .records import FrontierBid, PlanningSnapshot


def readonly(array, *, copy=False):
    if array is None:
        return None
    result = array.copy() if copy else array.view()
    result.flags.writeable = False
    return result


def frozen_grid(world):
    return OccupancyGrid2D(readonly(world.grid), world.params, values=world.values)


def connected_start(world, xy, distances, radius):
    """The inventory may have moved the origin out of an inflation skirt, never through a wall."""
    x, y = world.world_to_grid(*xy)
    if not world.in_bounds(x, y) or not world.is_free(x, y):
        return None
    if distances[y, x] == 0:
        return x, y
    for row, col in zip(*np.nonzero(distances == 0)):
        if (math.dist(world.grid_to_world(col, row), xy) <= radius + 1e-9
                and line_of_sight_clear(world.grid != world.values.free, x, y, col, row)):
            return int(col), int(row)
    return None


def _measurements(obs, world, plane, stride, height):
    """Only directly sensed cells can train a conversion, never a bump or a borrowed cell."""
    depth = obs.depth_m
    good = (depth > obs.camera.min_depth_m) & (depth < obs.camera.max_depth_m)
    if obs.depth_filled is not None:
        good &= ~obs.depth_filled
    points = backproject_depth(np.where(good, depth, np.nan), obs.camera, obs.pose, stride)
    z = points[:, 2] - plane
    points = points[(abs(z) <= .1) | ((z >= .15) & (z <= height + .05))]
    x, y = np.floor((points[:, :2] - (world.origin_x, world.origin_y)) / world.resolution).astype(int).T
    valid = (x >= 0) & (x < world.width) & (y >= 0) & (y < world.height)
    mask = np.zeros(world.grid.shape, bool)
    mask[y[valid], x[valid]] = True
    return readonly(mask & (world.grid != world.values.unknown))


def _bids(p, obs, world, inv, squeeze):
    search, width, floor = p.frontiers, world.width, p.mapping.floor_id
    admissible = search._candidates(obs, world)
    represented = set(search.blocked_cells) | set(search.gaps)
    for i, n in sorted(search.nodes.items()):
        represented.update(n.goal_cells)
        record = search.ledger.nodes[i]
        latest = record.history[-1] if record.history else {}
        d = float(inv.distance_m[n.cell[1], n.cell[0]])
        raw = search.scores.get(i)
        retry = obs.step < search.retry_after.get(i, 0)
        ok = (i in admissible or i == search.current and record.visited_step is None and not retry)
        track = search.registry.by_id.get(i)
        yield FrontierBid(n.floor_id, i, n.cell, n.xy, n.anchor_xy or n.xy, frozenset(n.rows * width + n.cols),
                          record.state, record.visited_step is not None, retry, ok and math.isfinite(d), raw,
                          p.settings.frontier_lifecycle.routing_probability(raw) if raw is not None else None,
                          latest.get("quality"), latest.get("through"), tuple(record.frames), latest.get("step"),
                          d if math.isfinite(d) else None, birth_faces=track.faces if track else frozenset())
    allowed = {g.cell for g in p.sweep.admissible(obs, world, inv.goals)}
    for g, c in zip(inv.goals, inv.clusters):
        if g.cell in represented or g.cell not in allowed:
            continue
        x, y = g.cell
        yield FrontierBid(floor, y * width + x, g.cell, g.xy, g.xy, frozenset(c.rows * width + c.cols),
                          d_m=float(inv.distance_m[y, x]), source="geometric")
    if squeeze:
        for g in p.fallback.squeeze_goals(obs, world):
            x, y = g.cell
            if g.cell not in represented and not np.isfinite(inv.distance_m[y, x]):
                yield FrontierBid(floor, y * width + x, g.cell, g.xy, g.xy, frozenset((y * width + x,)),
                                  d_m=float(g.geodesic_m), source="squeeze")


def capture(p, obs, world, epoch, *, squeeze=False):
    search, floor, raw = p.frontiers, p.mapping.floor_id, p.last_observed_world
    inv, xy = search.inventory, (obs.pose.x, obs.pose.y)
    distance = inv.distance_m if inv is not None else None
    observed = p.sight.observed_mask(world, floor)
    resolved = p.sight.resolved(world, floor)
    reason = depot = None
    if inv is None or obs.step != search.inventory_step or p.mapping.integrated_step != obs.step:
        reason = "stale_inventory"
    elif (raw.params != world.params or raw.grid.shape != world.grid.shape or distance.shape != world.grid.shape
          or any(n.floor_id != floor for n in search.nodes.values()) or p.mapping.atlas.in_transition):
        reason = "wrong_grid"
    elif observed is None or resolved is None:
        reason = "missing_sight"
    else:
        depot = connected_start(world, xy, distance, p.settings.body_radius_m)
        if depot is None:
            reason = "disconnected_start"
    bids = tuple(_bids(p, obs, world, inv, squeeze)) if reason is None else ()
    order = tuple(search.order)
    live = {b.node_id: b.raw_p for b in bids if b.admissible and b.source == "visual" and b.raw_p is not None}
    compatible = (all(i in live and live[i] == search.order_bids.get(i) for i in order)
                  and (search.current is None or search.current in live))
    if not compatible:
        order = ()
    record = search.order_record if order else None
    return PlanningSnapshot(
        obs.step, epoch, p.mapping.map_revision, floor, xy, obs.pose.yaw, frozen_grid(raw), frozen_grid(world),
        readonly(resolved), readonly(observed, copy=True), readonly(distance), search.inventory_step, bids, order,
        record.capped if record else (), record.source if record else "", record.route_source if record else "",
        record.status if record else "", record.guarantee if record else "", search.current,
        sum(b.status == "pending" and b.source == "visual" for b in bids), reason is None, reason,
        len(inv.clusters) if inv is not None else 0, record, readonly(p.navigation_cost(world)),
        readonly(p.preferred_cost(world)), _measurements(obs, raw, p.mapping.atlas.elevation_m,
                                                       p.settings.depth_stride, p.settings.body_height_m),
        depot, obs.camera.max_depth_m)
