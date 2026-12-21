"""Physical portal association and independent proof of a signed, reachable flight."""
from __future__ import annotations

from dataclasses import replace
import math
from statistics import median

import numpy as np
from scipy.spatial import cKDTree

from sparx_agency.core.planning.object_search.world_model.stair_terrain import stair_profile
from sparx_agency.core.planning.object_search.world_model.standing_floor import standable_cells
from sparx_agency.core.planning.planners.common.grid_geometry_2d import line_cells
from .action_budget import angle
from .records import Portal, PortalState as State, StairEvidence
from .settings import VisualMultiFloorSettings


def reliability(c, o, j, n, failures):
    score = .35 * c + .20 * min(1., o / .25) + .25 * min(1., j / 4.) + .20 * min(1., n / 3.) - .15 * failures
    return min(1., max(0., score))


def independent(a, b, settings):
    return (math.dist(a[0][:2], b[0][:2]) >= settings.independent_m - 1e-9
            or max(angle(a[1], b[1]), abs(a[2] - b[2])) >= math.radians(settings.independent_deg) - 1e-9)


def flight_geometry(path, sign, plane):
    """Trim the flat approach, retaining two samples before the last near-plane point."""
    if not path:
        return None
    start = next((i for i, p in enumerate(path) if sign * (p[2] - plane) > .10), None)
    if start is None or not start:
        return None
    flat = path[start - 1]
    distinct = [p for p in path[start:] if math.dist(flat[:2], p[:2]) > 1e-9]
    if not distinct:
        return None
    end = next((p for p in distinct if math.dist(p[:2], flat[:2]) >= .4), distinct[-1])
    axis = math.atan2(end[1] - flat[1], end[0] - flat[0])
    near = max((i for i, p in enumerate(path) if abs(p[2] - plane) < .2), default=0)
    return tuple(path[max(0, near - 2):]), axis, tuple(path[start:])


def measured_profile(terrain, path, sign):
    """Only horizontal samples may certify risers; interpolation can still connect steps."""
    measured = []
    for point in path:
        x, y = terrain.world.world_to_grid(*point[:2])
        if terrain.measured[y, x]:
            z = float(terrain.measured_heights[y, x])
            if abs(z - point[2]) <= terrain.params.stable_height_m:
                measured.append((*point[:2], z))
    return stair_profile(measured, sign, terrain.params)


def local_path(terrain, sign, plane, component, grid, *, excluded=()):
    if not component or terrain.world is None:
        return None
    tree = cKDTree(grid.positions(component))
    routes = terrain.routes
    d = terrain.distances[0] * terrain.resolution
    rise = sign * (terrain.heights[routes.y, routes.x] - plane)
    finite = np.flatnonzero((d < 5.) & (rise >= terrain.params.stair_min_rise_m))
    order = np.lexsort((routes.x[finite], routes.y[finite], .12 * d[finite] - rise[finite]))
    for index in finite[order]:
        cell = int(routes.x[index]), int(routes.y[index])
        path = terrain.path(cell)
        geometry = flight_geometry(path, sign, plane)
        if geometry is None:
            continue
        trimmed, axis, off = geometry
        if any(math.dist(trimmed[0][:2], entry[:2]) < 1.25 and angle(axis, yaw) <= math.pi/4
               for entry, yaw in excluded):
            continue
        if tree.query(np.asarray(off)[:, :2])[0].min() > .5 + 1e-9:
            continue
        profile = stair_profile(path, sign, terrain.params)
        proof = measured_profile(terrain, path, sign)
        if profile and proof:
            return tuple(path), min(profile[0], proof[0]), min(profile[1], proof[1])
    return None


def _stands(portal, snap, grid, radius, possible):
    """Entry and inspection are separate minimizations on the real (not snapped) floor graph."""
    world, raw = snap.guarded_world, snap.raw_world
    y, x = np.nonzero(possible)
    if not len(x):
        return None, None
    xy = np.column_stack((world.origin_x + (x + .5) * world.resolution, world.origin_y + (y + .5) * world.resolution))
    rim = grid.positions(portal.support_cells) if portal.support_cells else np.asarray([portal.centroid_xy])
    distances, nearest = cKDTree(rim).query(xy)
    target = portal.measured_entry
    entry, stand = [], []
    entry_distances = np.linalg.norm(xy - target[:2], axis=1) if target else None
    candidates = (distances >= .50 - 1e-9) & (distances <= 2. + 1e-9)
    if target:
        candidates |= entry_distances <= radius + 1e-9
    for i in np.flatnonzero(candidates):
        cell = int(x[i]), int(y[i])
        here, point = tuple(map(float, xy[i])), rim[nearest[i]]
        if portal.axis_yaw is not None:
            aim = math.atan2(point[1] - here[1], point[0] - here[0])
            if angle(aim, portal.axis_yaw) > math.pi / 2:
                continue
        d = float(snap.distance_m[y[i], x[i]])
        end = world.world_to_grid(*point)
        if not world.in_bounds(*end):
            continue
        if .5 - 1e-9 <= distances[i] <= 2 + 1e-9 and all(
                world.is_free(a, b) for a, b in line_cells(*cell, *end)[:-1]):
            stand.append((d, distances[i], y[i], x[i], here))
        if target and entry_distances[i] <= radius + 1e-9:
            end = world.world_to_grid(*target[:2])
            if world.in_bounds(*end) and all(world.is_free(a, b) and raw.is_free(a, b)
                                             for a, b in line_cells(*cell, *end)[:-1]):
                entry.append((entry_distances[i], d, y[i], x[i], (*here, portal.anchor_z)))
    return min(entry)[-1] if entry else None, min(stand)[-1] if stand else None


class PortalRegistry:
    def __init__(self, state, grid, settings=VisualMultiFloorSettings()):
        self.state, self.grid, self.settings = state, grid, settings
        self.cfg = settings.inspection
        self.portals, self.events = {}, []
        self.revision = 0

    def on_floor(self, floor):
        return [p for p in self.portals.values() if p.floor_id == floor]

    def _new(self, floor, sign, plane, centre, step):
        i = self.state.next_portal_id
        self.state.next_portal_id += 1
        p = self.portals[i] = Portal(i, floor, sign, plane, centre, first_step=step)
        self.events.append(dict(step=step, portal_id=i, floor=floor, direction=sign, event="created"))
        return p

    def _associate(self, e, geometry, plane):
        candidates = []
        for p in self.on_floor(e.floor_id):
            if p.direction != e.direction:
                continue
            if geometry and p.measured_entry is not None:
                distance = math.dist(geometry[0][0][:2], p.measured_entry[:2])
                if distance >= 1.25 or p.axis_yaw is None or angle(geometry[1], p.axis_yaw) > math.pi / 4 + 1e-9:
                    continue
            else:
                distance = math.dist(p.centroid_xy, e.centre_xy)
                if distance > .75 and e.component_cells.isdisjoint(p.support_cells):
                    continue
            candidates.append((distance, p.id))
        if candidates:
            return self.portals[min(candidates)[1]]
        return self._new(e.floor_id, e.direction, plane, e.centre_xy, e.step)

    def _expire(self, p, step):
        p.evidence_keys[:] = [hit for hit in p.evidence_keys if step - hit.step < self.cfg.history_actions]
        p.independent_hits = len(p.evidence_keys)
        if not p.independent_hits:
            p.reliability, p.confidence, p.overlap = 0., None, None
        else:
            p.confidence = median(hit.confidence for hit in p.evidence_keys)
            p.overlap = median(hit.overlap for hit in p.evidence_keys)
            p.reliability = reliability(p.confidence, p.overlap, p.risers, p.independent_hits, p.failures)
        if not self.confirmed(p, step):
            p.reliability = 0.
        if p.state in (State.COMPLETED, State.TRAVERSING, State.RETREATING, State.SAFE_HALT):
            return
        if p.rejected_step is not None:
            if (step < p.cooldown_until or not self.confirmed(p, step)
                    or p.last_geometry_step <= p.rejected_step):
                p.state = State.REJECTED
                return
            p.rejected_step = None
            p.clear_views.clear()
        if step < p.cooldown_until or p.failures >= self.settings.recovery.failed_flights:
            p.state = State.COOLDOWN
        elif not self.confirmed(p, step):
            if p.state != State.INSPECTING:
                p.state = State.HYPOTHESIS
        elif p.state not in (State.SELECTED, State.APPROACHING, State.VALIDATING):
            p.state = State.CONFIRMED

    def confirmed(self, p, step):
        hits = [e for e in p.evidence_keys if 0 <= step - e.step < self.cfg.history_actions]
        return (len(hits) >= 2 and p.risers >= 3 and p.rise_m >= .4 and p.axis_yaw is not None
                and p.last_geometry_step > p.contradiction_step
                and 0 <= step - p.last_geometry_step < self.cfg.history_actions
                and (p.direction > 0 or any(hit.pitch > 0 for hit in hits)))

    def _record(self, e, plane, proof=None):
        geometry = flight_geometry(e.path_xyz, e.direction, plane)
        p = self._associate(e, geometry, plane)
        if e.step != p.last_step:
            p.last_step, p.observations = e.step, p.observations + 1
        if geometry and p.edge_id is None:
            trimmed, p.axis_yaw, off = geometry
            p.measured_entry, p.path = trimmed[0], trimmed
            old_extent = abs(p.mask_path[-1][2] - p.anchor_z) if p.mask_path else 0.
            if abs(off[-1][2] - p.anchor_z) > old_extent + .08:
                p.mask_path = off
        if proof and geometry:
            p.last_geometry_step = e.step
            p.risers, p.rise_m = proof
        if e.source == "semantic" or not p.evidence_keys and e.source != "terrain":
            p.centroid_xy, p.support_cells = e.centre_xy, p.support_cells | e.component_cells
        if (e.source == "semantic" and e.frame_status == "answered" and e.measured_pixels and e.measured_cells
                and e.confidence is not None and self.cfg.box_fraction <= e.confidence <= 1.
                and e.overlap is not None and 0 < e.overlap <= 1.
                and e.red_pixels is not None and e.red_pixels > self.cfg.pixel_threshold
                and (e.pitch > 0) == (e.direction < 0)):
            p.last_semantic_step = e.step
            pose = e.pose_xyz, e.yaw, e.pitch
            if all(hit.step != e.step and independent(pose, (hit.pose_xyz, hit.yaw, hit.pitch), self.cfg)
                   for hit in p.evidence_keys):
                p.evidence_keys.append(e)
                p.inspections = 0
                p.clear_views.clear()
                self.revision += 1
                self.events.append(dict(step=e.step, portal_id=p.id, event="independent_hit", direction=e.direction,
                                        pitch=e.pitch, measured_pixels=e.measured_pixels, cells=len(e.component_cells),
                                        confidence=e.confidence, overlap=e.overlap, risers=e.risers))
        self._expire(p, e.step)
        return p

    def observe(self, obs, plane, evidence, terrain):
        floor, epoch = self.state.active_floor, self.state.visit_epoch
        for p in self.on_floor(floor):
            self._expire(p, obs.step)
        if floor is None:
            return
        used = {1: [], -1: []}
        trial = None
        for e in sorted(evidence, key=lambda e: (e.source != "semantic", -len(e.component_cells), min(e.component_cells))):
            if (e.floor_id, e.epoch, e.step) != (floor, epoch, obs.step):
                raise ValueError("stale stair evidence")
            proof = None
            if e.source == "semantic" and e.measured_cells:
                trial = trial or terrain.traversal_grid(obs.pose)
                matched = local_path(trial, e.direction, plane, e.measured_cells, self.grid, excluded=used[e.direction])
                if matched:
                    path, risers, rise = matched
                    e = replace(e, path_xyz=path, risers=risers, rise_m=rise)
                    proof = risers, rise
                elif local_path(trial, -e.direction, plane, e.measured_cells, self.grid):
                    e = replace(e, frame_status="contradictory_sign")
            p = self._record(e, plane, proof)
            if e.frame_status == "contradictory_sign":
                p.contradiction_step = obs.step
                self._expire(p, obs.step)
                self.events.append(dict(step=obs.step, portal_id=p.id, event="contradictory_sign",
                                        direction=e.direction, pitch=e.pitch))
            if proof:
                used[e.direction].append((p.measured_entry, p.axis_yaw))
                if p.edge_id is not None and p.axis_yaw is None:
                    raise ValueError("missing edge orientation")
        for item in terrain.candidates:
            path = tuple(item["path"])
            geometry = flight_geometry(path, item["direction"], plane)
            if geometry:
                centre = geometry[2][0][:2]
                pose = obs.pose
                e = StairEvidence(obs.step, floor, epoch, item["direction"], (pose.x, pose.y, pose.z),
                                  pose.yaw, pose.camera_pitch, "terrain", frozenset(), centre, path_xyz=path)
                p = self._record(e, plane)
                # A later clear footing view may corroborate a previously fused, still-live component.
                if p.evidence_keys and p.last_geometry_step != obs.step:
                    cells = frozenset().union(*(hit.measured_cells for hit in p.evidence_keys))
                    close = cKDTree(self.grid.positions(cells)).query(np.asarray(geometry[2])[:, :2])[0].min()
                    profile = measured_profile(terrain, path, p.direction)
                    if close <= .50 + 1e-9 and profile:
                        p.last_geometry_step, p.risers, p.rise_m = obs.step, profile[0], profile[1]
                        self._expire(p, obs.step)

    def locate(self, snap, allowed, terrain=None):
        portals = self.on_floor(snap.floor_id)
        if snap.valid and portals:
            possible = (np.isfinite(snap.distance_m) & np.isfinite(snap.cost)
                        & standable_cells(snap.guarded_world, .18) & standable_cells(snap.raw_world, .18))
            if terrain is not None and terrain.world is not None:
                world = snap.guarded_world
                reference = terrain._floor_height
                if reference is not None and self.state.active_floor == snap.floor_id:
                    rows, cols = np.nonzero(terrain.measured & (abs(terrain.measured_heights - reference)
                                                               > terrain.params.stable_height_m))
                    x, y = terrain.world.grid_to_world(cols, rows)
                    gx = np.floor((x - world.origin_x) / world.resolution).astype(int)
                    gy = np.floor((y - world.origin_y) / world.resolution).astype(int)
                    inside = (gx >= 0) & (gx < world.width) & (gy >= 0) & (gy < world.height)
                    possible[gy[inside], gx[inside]] = False
        for p in portals:
            self._expire(p, snap.step)
            if not snap.valid:
                p.entry = p.inspection_xy = None
                continue
            p.entry, p.inspection_xy = _stands(p, snap, self.grid, self.cfg.entry_radius_m, possible)
            if p.state == State.CONFIRMED and self.eligible(p, snap.step) and allowed(p):
                p.state = State.AVAILABLE

    def eligible(self, p, step):
        return (p.floor_id == self.state.active_floor and p.entry is not None and self.confirmed(p, step)
                and p.rejected_step is None and step >= p.cooldown_until
                and p.state not in (State.COMPLETED, State.SAFE_HALT, State.RETREATING, State.TRAVERSING)
                and p.reliability >= self.settings.scheduler.reliability_fraction
                and p.failures < self.settings.recovery.failed_flights)

    def validate(self, p, obs, terrain, spec):
        """Refresh signed support at the rim without giving the trial raster motion authority."""
        if (not self.eligible(p, obs.step) or obs.step - p.last_semantic_step > self.cfg.recent_actions
                or angle(obs.pose.yaw, p.axis_yaw) > spec.turn_angle_rad / 2 + 1e-9):
            return None
        trial = terrain.traversal_grid(obs.pose)
        trial.strict_support = True
        cells = frozenset().union(*(e.measured_cells for e in p.evidence_keys))
        match = local_path(trial, p.direction, p.anchor_z, cells, self.grid)
        if not match:
            return None
        path, risers, rise = match
        guide, axis, _ = flight_geometry(path, p.direction, p.anchor_z)
        if (angle(axis, p.axis_yaw) > math.pi / 4 + 1e-9
                or math.dist(guide[0][:2], p.measured_entry[:2]) >= 1.25
                or not trial.permits(obs.pose, spec.forward_step_m)
                or not trial.permits(obs.pose, spec.forward_step_m + terrain.resolution)):
            return None
        end = (obs.pose.x + spec.forward_step_m * math.cos(obs.pose.yaw),
               obs.pose.y + spec.forward_step_m * math.sin(obs.pose.yaw))
        if min(math.dist(end, pt[:2]) for pt in path) > terrain.resolution * math.sqrt(2):
            return None
        p.last_geometry_step, p.risers, p.rise_m = obs.step, risers, rise
        self._expire(p, obs.step)
        return guide if self.eligible(p, obs.step) else None

    def clear_view(self, p, obs, points, answered, profile):
        if not answered or profile or p.last_semantic_step == obs.step or p.rejected_step is not None:
            return False
        pose = (obs.pose.x, obs.pose.y, obs.pose.z), obs.pose.yaw, obs.pose.camera_pitch
        if not all(independent(pose, previous, self.cfg) for previous in p.clear_views):
            return False
        rim = p.measured_entry[:2] if p.measured_entry else p.centroid_xy
        nearby = points[np.linalg.norm(points[:, :2] - rim, axis=1) <= .5]
        cells = self.grid.cells(nearby)
        flat = self.grid.cells(nearby[abs(nearby[:, 2] - p.anchor_z) <= .12])
        if len(cells) < 10 or len(flat) < .8 * len(cells):
            return False
        p.clear_views.append(pose)
        p.misses += 1
        if len(p.clear_views) < 2:
            return False
        p.rejected_step, p.cooldown_until, p.state = obs.step, obs.step + 100, State.REJECTED
        p.evidence_keys.clear()
        self._expire(p, obs.step)
        self.events.append(dict(step=obs.step, portal_id=p.id, event="flat_rim_rejected"))
        return True

    def defer(self, p, step, reason, *, physical=False):
        if physical:
            p.failures += 1
        p.cooldown_until = max(p.cooldown_until, step + (100 if physical else self.cfg.cooldown_actions))
        p.state, p.reason = (State.REJECTED if p.rejected_step is not None else State.COOLDOWN), reason
        self.events.append(dict(step=step, portal_id=p.id, event="deferred", reason=reason, failures=p.failures,
                                cooldown_until=p.cooldown_until))

    def complete(self, p, edge, step, flight_actions):
        p.destination, path = edge.oriented(p.floor_id)
        p.path = tuple(path)
        p.edge_id, p.state = edge.id, State.COMPLETED
        _, inverse = edge.oriented(p.destination)
        geometry = flight_geometry(inverse, -p.direction, inverse[0][2])
        reverse = self._new(p.destination, -p.direction, inverse[0][2], inverse[0][:2], step)
        reverse.edge_id, reverse.destination = edge.id, p.floor_id
        reverse.path = tuple(inverse)
        reverse.previous_flight_actions = flight_actions
        if geometry:
            reverse.measured_entry, reverse.axis_yaw, reverse.mask_path = geometry[0][0], geometry[1], geometry[2]
            reverse.centroid_xy = geometry[2][0][:2]
        reverse.avoid_floors.add(p.floor_id)
        return reverse

    @staticmethod
    def projection(p):
        if not p.path or p.measured_entry is None:
            raise ValueError("no measured portal to project")
        record = dict(id=p.id, floor_id=p.floor_id, direction=p.direction, entry=p.entry or p.measured_entry,
                      path=p.path, mask_path=p.mask_path, anchor_z=p.anchor_z, destination=p.destination,
                      cooldown_until=p.cooldown_until, observations=p.observations, last_step=p.last_step,
                      selected_by=p.selected_by, avoid_floors=sorted(p.avoid_floors))
        if p.edge_id is not None:
            record["edge_id"] = p.edge_id
        return record
