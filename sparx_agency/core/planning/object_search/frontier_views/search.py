"""Live frontier valuation and routing. Scores live for an episode; routes live only while their node does."""
from __future__ import annotations

from dataclasses import asdict, replace
import math
import time

from sparx_agency.core.planning.exploration.room_costs import build_instance
from sparx_agency.core.planning.exploration.frontier_ranking import accessible_frontiers
from sparx_agency.core.planning.exploration.room_search_policy import RoomCandidate
from sparx_agency.core.planning.object_search.frontier_views.nodes import NodeSettings, frontier_nodes
from sparx_agency.core.planning.object_search.frontier_views.registry import AnchoredRegistry
from sparx_agency.core.planning.object_search.frontier_views.score_ledger import BLOCKED, SCORED, ScoreLedger
from sparx_agency.core.planning.object_search.frontier_views.scoring import ask_frontier, marked_view
from sparx_agency.core.planning.object_search.frontier_views.selection import challenger, initial_views, pose_key
from sparx_agency.core.planning.object_search.frontier_views.settings import ViewSettings
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError

VLM = "frontier_vlm"


class FrontierSearch:
    """Observe and score even when another behavior owns motion. Only ``plan`` may issue a command."""

    def __init__(self, policy, *, first_frame=0, prior_calls=0, first_id=0):
        self.policy = policy
        self.first_frame = first_frame
        lifecycle = policy.settings.frontier_lifecycle
        self.anchored = lifecycle.mode != 'legacy'
        self.registry = AnchoredRegistry(lifecycle, first_id) if self.anchored else NodeSettings().registry()
        self.ledger = ScoreLedger(lifecycle=lifecycle)
        self.view_settings = lifecycle.limit_views(ViewSettings())
        self.checked_step = {}
        self.partial_views = {}
        self.order_dirty = False
        self.scores = {}
        self.nodes = {}
        self.blocked_cells = set()
        self.current = None
        self.order = []
        self.calls = prior_calls
        self.inventory = None
        self.inventory_step = -1

    def refresh(self, obs, world, *, on_floor):
        """One extraction from observed occupancy. No room labels or room membership."""
        self.inventory, self.inventory_step = None, int(obs.step)
        if not on_floor and self.anchored:
            self.nodes, self.blocked_cells = {}, set()
            self.ledger.observe(obs.step, ())
            return  # a frozen/other floor is not evidence that an edge disappeared
        if on_floor:
            p = self.policy
            self.inventory = accessible_frontiers(
                world, p.navigation_cost(world), None, (obs.pose.x, obs.pose.y), obs.pose.yaw,
                p.sweep.settings.ranking, preferred_cost=p.preferred_cost(world), frontier_world=p.sight.overlay(world))
        self.observe(obs, world, self.inventory.clusters if self.inventory is not None else ())

    def observe(self, obs, world, clusters):
        p = self.policy
        arrival = p.converter_params.goal_tolerance_m + world.resolution
        settled = p.sight.resolved(world)
        if self.anchored:
            nodes = self.registry.update(world, clusters, p.mapping.floor_id, obs.step, (obs.pose.x, obs.pose.y), arrival,
                                         settled=settled, observed=p.last_observed_world,
                                         distances=self.inventory.distance_m if self.inventory is not None else None)
            for t in self.registry.retirements:
                i = t.birth.node_id
                self.ledger.retire(i, t.born, obs.step, t.reason)
                self.scores.pop(i, None)
                self.partial_views.pop(i, None)
                self.order = [other for other in self.order if other != i]
                if self.current == i:
                    self.current = None
                if p.route_memory.kind == 'frontier/%d' % i:
                    p.route_memory.clear('frontier_' + t.reason)
                    p._route = p._goal = None
                # Do not blacklist a disk: a successor inside it may already be visible.
            self.blocked_cells = self.registry.blocked_cells
        else:
            nodes = frontier_nodes(world, clusters, self.registry, p.mapping.floor_id)
        self.nodes = {n.node_id: n for n in nodes}
        self.ledger.observe(obs.step, self.nodes)
        if not self.anchored:
            self.blocked_cells = {c for n in nodes if self.ledger.nodes[n.node_id].state == BLOCKED for c in n.goal_cells}
            for node in nodes:
                if math.dist((obs.pose.x, obs.pose.y), node.xy) <= arrival:
                    if self.ledger.nodes[node.node_id].visited_step is None:
                        p._visited_frontiers.append(node.xy)
                    self.ledger.mark_visited(node.node_id, obs.step)
        if p.fallback.service_unavailable(VLM, obs.step):
            return
        records = p.frame_log.records
        pending = [self.evidence_node(i) for i in self.ledger.pending()]
        if pending:
            views = initial_views(world, pending, (r for r in records.values() if r.step >= self.first_frame), obs.camera,
                                  self.view_settings, settled, obs.pose.z, fill=self.ledger.accumulating)
            for i in self.ledger.due(views):
                if not self._ask(obs, i, views[i], records):
                    return
        for i in self.ledger.upgradable():
            record = self.ledger.nodes[i]
            since = max(record.history[-1]['step'], self.checked_step.get(i, -1))
            if obs.step <= since:
                continue
            retained = self.partial_views[i] if self.ledger.accumulating else ()
            update = challenger(world, self.evidence_node(i), records, record.history, since, obs.camera,
                                self.view_settings, settled, obs.pose.z, retained=retained)
            if update and self.ledger.improved(i, *update):
                record.upgrade_attempts += 1
                if not self._ask(obs, i, update[0], records, upgrade=True) or not self.ledger.accumulating:
                    break  # retain cursor on failure; the historical gain policy budgets one attempt per observation
            self.checked_step[i] = obs.step

    def evidence_node(self, i):
        return self.registry.by_id[i].birth if self.anchored else self.nodes[i]

    def _ask(self, obs, i, chosen, records, upgrade=False):
        p = self.policy
        images = [marked_view(p.frame_log.rgb(v.name), v.window) for v in chosen.views]
        started = time.monotonic()
        self.calls += 1
        try:
            probability = ask_frontier(p.vlm_client, p.target.query, images, depth_limit_m=obs.camera.max_depth_m)
        except ObjNavInternalError:
            raise
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            p.fallback.note_service_failure(obs, VLM, exc)
            return False
        finally:
            p.telemetry.latencies[VLM].append((time.monotonic() - started) * 1000)
        p.fallback.note_service_success(VLM)
        evidence = dict(quality=chosen.score, through=chosen.through_fraction, probability=probability,
                        xy=self.nodes[i].xy, poses=[pose_key(records[v.name]) for v in chosen.views])
        self.ledger.mark_scored(i, obs.step, chosen.names, evidence=evidence, upgrade=upgrade)
        if self.ledger.accumulating:
            if len(chosen.views) < self.view_settings.max_frames:
                self.partial_views[i] = chosen.views
            else:
                self.partial_views.pop(i, None)
            # A new bid (even an equal value at a new pose) invalidates the old route ordering.
            self.order_dirty = True
        elif upgrade and probability != self.scores[i]:
            self.order_dirty = True
        self.scores[i] = probability
        return True

    def _order(self, obs, world, candidates):
        p = self.policy
        goals = {i: node.xy for i, node in candidates.items()}
        routing = {i: p.settings.frontier_lifecycle.routing_probability(self.scores[i]) for i in goals}
        instance, dropped = build_instance(
            world, p.navigation_cost(world), goals, routing,
            depot_xy=(obs.pose.x, obs.pose.y), preferred_cost=p.preferred_cost(world),
            cruise_speed_mps=p.episode.action_spec.forward_step_m / p.settings.action_time_s)
        if instance.index_to_pid[instance.depot] != -1:
            return []  # no reachable start; do not substitute another node for the agent
        eligible = [RoomCandidate(i, "frontier", routing[i], routing[i], xy)
                    for i, xy in goals.items() if i not in dropped]
        if not eligible:
            return []
        order = p.solver(eligible, instance)
        record = asdict(p.solver.last)
        p._solver_records.append({k: None if isinstance(v, float) and not math.isfinite(v) else v
                                  for k, v in record.items()})
        self.order = list(order)
        return order

    def plan(self, obs, world):
        """Keep a safe route or solve from this pose over current, scored, unvisited nodes only."""
        p = self.policy
        candidates = {n.node_id: n for n in p.sweep.admissible(obs, world, self.nodes.values())
                      if self.ledger.nodes[n.node_id].state == SCORED
                      and self.ledger.nodes[n.node_id].visited_step is None}
        if self.current is not None and self.current not in candidates:
            if p.route_memory.kind == "frontier/%d" % self.current:
                p.route_memory.clear("frontier_visited_or_gone")
                p._route = p._goal = None
            self.current = None

        reorder, self.order_dirty = self.order_dirty, False
        if self.current is not None and not reorder:
            command = self._drive(obs, world, candidates.pop(self.current))
            if command is not None:
                return command
            self.current = None
        if candidates:
            for i in self._order(obs, world, candidates):
                command = self._drive(obs, world, candidates[i])
                if command is not None:
                    return command
        self.order = []
        self.current = None
        return None

    def _drive(self, obs, world, node):
        p, i = self.policy, node.node_id
        kind = "frontier/%d" % i
        if p.route_memory.kind == kind and p.route_memory.arrived(obs):
            # Still a candidate: its goal moved as the map grew. Do not idle at the old endpoint.
            p.route_memory.clear("frontier_goal_shifted")
        command = p._navigate(obs, world, node.xy, kind, exact_goal=True)
        if command is None:
            return None
        self.current = i
        info = dict(command.info, frontier_id=i, probability=self.scores[i])
        if p.settings.frontier_lifecycle.route_probability_floor:
            info['routing_probability'] = p.settings.frontier_lifecycle.routing_probability(self.scores[i])
        return replace(command, info=info)

    def diagnostics(self):
        """No pixels in the recording: the exact input frames are named in the ledger."""
        return {"calls": self.calls, "counts": self.ledger.counts(), "current": self.current,
                "nodes": {i: dict(asdict(r), probability=self.scores.get(i)) for i, r in self.ledger.nodes.items()}}
