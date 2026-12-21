"""Live frontier valuation and routing. Scores live for an episode; routes live only while their node does."""
from __future__ import annotations

from dataclasses import asdict, replace
import math
import time

from sparx_agency.core.planning.exploration.room_costs import build_instance
from sparx_agency.core.planning.exploration.frontier_ranking import accessible_frontiers
from sparx_agency.core.planning.exploration.room_search_policy import RoomCandidate
from sparx_agency.core.planning.exploration.rpt_room_solver import RPT_STAR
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
        self.softened = lifecycle.softened
        self.anchored = lifecycle.mode != 'legacy'
        self.registry = AnchoredRegistry(lifecycle, first_id) if self.anchored else NodeSettings().registry()
        self.ledger = ScoreLedger(lifecycle=lifecycle)
        self.view_settings = lifecycle.limit_views(ViewSettings())
        self.checked_step = {}
        self.partial_views = {}
        self.scores = {}
        self.nodes = {}
        self.blocked_cells = set()
        self.target = None
        self.order = []
        self.order_bids = {}
        self.order_record = None
        self.review = None
        self.review_step = -1
        self.frame_filter = None
        self.inventory_floor = self.inventory_shape = None
        self.reviewed = set()        # scored alternatives already compared for this leg
        self.review_after = 0
        self.retry_after = {}       # temporary ID-specific stall backoff, not a discovery
        self.challenge_stats = dict(solves=0, switches=0)
        self.calls = prior_calls
        self.inventory = None
        self.inventory_step = -1
        self.gaps = {}  # this extraction only; the geometric fallback may still try these last
        self.cluster_counts = []
        self.clustering_ms = []

    @property
    def current(self):
        return self.target.node_id if self.target is not None else None

    def release(self, reason, *, keep_order=False):
        """Release only our own path; a closing or recovery route belongs to its owner."""
        p = self.policy
        if self.target is not None and p.route_memory.kind == 'frontier/%d' % self.current:
            p.route_memory.clear(reason)
            p._route = p._goal = None
        self.target = None
        if not keep_order:
            self.order.clear()
            self.order_bids.clear()
            self.order_record = None

    def _remove_from_order(self, i):
        self.order_bids.pop(i, None)
        if i in self.order:
            self.order.remove(i)

    def refresh(self, obs, world, *, on_floor):
        """One extraction from observed occupancy. No room labels or room membership."""
        self.inventory, self.inventory_step = None, int(obs.step)
        self.inventory_floor = self.policy.mapping.floor_id
        self.inventory_shape = world.grid.shape
        self.gaps = {}
        if not on_floor and self.anchored:
            self.release('floor_transition')
            self.nodes, self.blocked_cells = {}, set()
            self.ledger.observe(obs.step, ())
            return  # a frozen/other floor is not evidence that an edge disappeared
        if on_floor:
            p = self.policy
            started = time.perf_counter()
            self.inventory = accessible_frontiers(
                world, p.navigation_cost(world), None, (obs.pose.x, obs.pose.y), obs.pose.yaw,
                p.sweep.settings.ranking, preferred_cost=p.preferred_cost(world), frontier_world=p.sight.overlay(world),
                partition=p.settings.frontier_lifecycle.partition)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self.clustering_ms.append(elapsed_ms)
            self.cluster_counts.append(len(self.inventory.clusters))
            p.telemetry.latencies["frontier_clustering"].append(elapsed_ms)
            if p.frontier_gaps is not None:
                self.gaps = p.frontier_gaps.probe(world, self.inventory.goals, p.sight)
        # Keep the complete inventory for fallback. Refuse gaps before they can
        # seed a merged visual node, without labelling a hidden edge discovered.
        clusters = self.inventory.clusters if self.inventory is not None else ()
        if self.gaps:
            clusters = tuple(c for c in clusters if c.cell not in self.gaps)
        self.observe(obs, world, clusters)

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
                if self.current == i:
                    self._remove_from_order(i)
                    self.release('frontier_' + t.reason, keep_order=t.reason == 'reached')
                # Do not blacklist a disk: a successor inside it may already be visible.
            self.blocked_cells = self.registry.blocked_cells
        else:
            nodes = frontier_nodes(world, clusters, self.registry, p.mapping.floor_id)
        self.nodes = {n.node_id: n for n in nodes}
        if self.softened and self.current is not None and self.current not in self.nodes:
            self.release('frontier_missing')  # keep its evidence: absence alone is not retirement
        self.ledger.observe(obs.step, self.nodes)
        if not self.anchored:
            self.blocked_cells = {c for n in nodes if self.ledger.nodes[n.node_id].state == BLOCKED for c in n.goal_cells}
            for node in nodes:
                if math.dist((obs.pose.x, obs.pose.y), node.xy) <= arrival:
                    if self.ledger.nodes[node.node_id].visited_step is None:
                        p._visited_frontiers.append(node.xy)
                    self.ledger.mark_visited(node.node_id, obs.step)

    def score(self, obs, world, eligible=None):
        """Batch deferred questions at a planning boundary, using only observations collected so far."""
        p = self.policy
        if p.fallback.service_unavailable(VLM, obs.step):
            return
        settled = p.sight.resolved(world)
        records = p.frame_log.records
        if self.frame_filter is not None:
            records = self.frame_filter(records)
        pending = [self.evidence_node(i) for i in self.ledger.pending() if eligible is None or i in eligible]
        if pending:
            views = initial_views(world, pending, (r for r in records.values() if r.step >= self.first_frame), obs.camera,
                                  self.view_settings, settled, obs.pose.z, fill=self.ledger.accumulating)
            for i in self.ledger.due(views):
                if not self._ask(obs, i, views[i], records):
                    return
        for i in self.ledger.upgradable():
            if eligible is not None and i not in eligible:
                continue
            record = self.ledger.nodes[i]
            since = max(record.history[-1]['step'], self.checked_step.get(i, -1))
            if obs.step <= since:
                continue
            retained = self.partial_views[i] if self.ledger.accumulating else ()
            if self.frame_filter is not None and (any(v.name not in records for v in retained)
                                                  or any(name not in records for name in record.frames)):
                continue
            update = challenger(world, self.evidence_node(i), records, record.history, since, obs.camera,
                                self.view_settings, settled, obs.pose.z, retained=retained)
            if update and self.ledger.improved(i, *update):
                record.upgrade_attempts += 1
                if not self._ask(obs, i, update[0], records, upgrade=True) or not self.ledger.accumulating:
                    break  # retain cursor on failure; the historical gain policy budgets one attempt per observation
            self.checked_step[i] = obs.step

    def evidence_node(self, i):
        return self.registry.by_id[i].birth if self.anchored else self.nodes[i]

    def resume_visit(self, step, prior_calls, first_id):
        """Retain dead faces and IDs, but invalidate live scores and all previous-visit views."""
        self.first_frame, self.calls = step, prior_calls
        self.registry.next_id = max(self.registry.next_id, first_id)
        self.checked_step.clear()
        self.partial_views.clear()
        self.nodes.clear()
        self.scores.clear()
        self.ledger = ScoreLedger(lifecycle=self.policy.settings.frontier_lifecycle)
        self.inventory, self.inventory_step = None, -1
        self.blocked_cells.clear()
        self.gaps.clear()
        self.release("fresh_visit")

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
        self.scores[i] = probability
        return True

    def _order(self, obs, world, candidates):
        p = self.policy
        cost = p.navigation_cost(world)
        # A* requires the exact standing cell. Do not rank a blocked cluster using a snapped proxy.
        goals = {i: n.xy for i, n in candidates.items()
                 if world.in_bounds(*n.cell) and math.isfinite(cost[n.cell[1], n.cell[0]])}
        if not goals:
            return []
        routing = {i: p.settings.frontier_lifecycle.routing_probability(self.scores[i]) for i in goals}
        instance, dropped = build_instance(
            world, cost, goals, routing,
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
        return list(order)

    def _candidates(self, obs, world):
        return {n.node_id: n for n in self.policy.sweep.admissible(obs, world, self.nodes.values())
                if self.ledger.nodes[n.node_id].visited_step is None and self.ledger.nodes[n.node_id].state != BLOCKED
                and obs.step >= self.retry_after.get(n.node_id, 0)}

    def _challenge(self, obs, world, live):
        """A new nearby bid can request a solve, not order a turn. Require RPT* to agree."""
        if self.inventory is None or obs.step < self.review_after:
            return None
        settings = self.policy.settings.frontier_lifecycle
        self.review_after = obs.step + settings.challenge_interval_steps
        distance = self.inventory.distance_m
        candidates = self._candidates(obs, world)
        nearby = {i for i, n in candidates.items() if i != live.node_id and i not in self.reviewed
                  and distance[n.cell[1], n.cell[0]] <= settings.challenge_range_m}
        if not nearby:
            return None
        pending = nearby - self.scores.keys()
        if pending:
            self.score(obs, world, pending)
        answered = nearby & self.scores.keys()
        self.reviewed.update(answered)

        def value(n):
            metres = max(self.policy.episode.action_spec.forward_step_m, distance[n.cell[1], n.cell[0]])
            return settings.routing_probability(self.scores[n.node_id]) / metres

        threshold = value(live) * (1 + settings.challenge_margin)
        better = {i for i in answered if value(candidates[i]) > threshold}
        if better:
            candidates[live.node_id] = live
            bids = {i: self.scores.get(i) for i in candidates}
            order = self._order(obs, world, {i: n for i, n in candidates.items() if i in self.scores})
            # A vetoed solve must not leave the previous solver's suffix in the diagnostics/cache.
            self.order = []
            if order:
                self.challenge_stats['solves'] += 1
            if order and self.policy.solver.last.source == RPT_STAR and order[0] in better:
                self.order, self.order_bids = order, bids
                self.order_record = self.policy.solver.last
                command = self._review(obs, world, "challenge")
                if command is not None:
                    return command
                command = self._drive(obs, world, candidates[order[0]])
                if command is not None:
                    self.challenge_stats['switches'] += 1
                    return command
                self.order = []
        return None

    def _continue_leg(self, obs, world):
        """Return the committed command or an ID not to retry on this decision."""
        p = self.policy
        i = self.current
        if i is None:
            return None, None
        live = self.nodes.get(i)
        if self.softened and live is None:  # includes a failed frontier observation
            self.release('frontier_missing')
            return None, i
        if self.softened and live.cell != self.target.cell and p.route_memory.kind == 'frontier/%d' % i:
            p.route_memory.clear('frontier_goal_shifted')  # re-aim A*, not the tour; never declare arrival at the old goal
        elif p.route_memory.kind == 'frontier/%d' % i and p.route_memory.arrived(obs):
            self.ledger.mark_visited(i, obs.step)
        if self.ledger.nodes[i].visited_step is not None:
            self.release('frontier_reached', keep_order=True)
            self._remove_from_order(i)
            return None, None
        if p.route_memory.cleared == 'forward_blocked' and self.target.xy in p._visited_frontiers:
            self.release('frontier_repeatedly_blocked')
            return None, i
        if self.softened:
            command = self._challenge(obs, world, live)
            if command is None and self.review is not None:
                command = self._review(obs, world, "committed")
            if command is None:
                command = self._drive(obs, world, live)
        else:
            if self.review is not None:
                command = self._review(obs, world, "committed")
                if command is not None:
                    return command, None
            command = self._drive(obs, world, self.target)
            if command is None and live is not None and live.xy != self.target.xy:
                command = self._drive(obs, world, live)
        if command is not None:
            return command, None
        if self.softened and p.route_memory.cleared == 'no_progress':
            self.retry_after[i] = obs.step + p.route_settings.progress_timeout_steps
        self.release('frontier_unreachable')
        return None, i

    def plan(self, obs, world):
        """Follow the pinned standing point first, then consume a compatible tour or score and solve."""
        command, failed = self._continue_leg(obs, world)
        if command is not None:
            return command
        candidates = self._candidates(obs, world)
        candidates.pop(failed, None)
        calls_before = self.calls
        self.score(obs, world, candidates)
        remaining = {i: n for i, n in candidates.items() if i in self.scores}
        bids = {i: self.scores[i] for i in remaining}
        if self.calls != calls_before or bids != self.order_bids:
            self.order = []
            self.order_record = None
        self.order_bids = bids
        while remaining:
            if not self.order:
                self.order = self._order(obs, world, remaining)
                if not self.order:
                    break
                self.order_record = self.policy.solver.last
            if self.review is not None:
                command = self._review(obs, world, "head")
                if command is not None:
                    return command
            i = self.order[0]
            command = self._drive(obs, world, remaining.pop(i))
            if command is not None:
                return command
            self.order.clear()  # Unreachable head: solve again over the reduced set.
            self.order_bids.pop(i, None)
            self.order_record = None
        return self._review(obs, world, "empty") if self.review is not None else None

    def _review(self, obs, world, trigger):
        if self.review is not None and self.review_step != obs.step:
            command = self.review(obs, world, trigger)
            # A periodic check that was not due must not consume the boundary if this head now fails.
            if command is not None or trigger != "committed":
                self.review_step = obs.step
            return command
        return None

    def _drive(self, obs, world, node):
        p, i = self.policy, node.node_id
        kind = "frontier/%d" % i
        command = p._navigate(obs, world, node.xy, kind, exact_goal=True, retire=False, keep_safe_path=not self.softened)
        if command is None:
            return None
        if self.softened and self.current != i:
            self.reviewed = {j for j, bid in self.order_bids.items() if bid is not None}
            self.review_after = obs.step + p.settings.frontier_lifecycle.challenge_interval_steps
        self.target = node
        info = dict(command.info, frontier_id=i, frontier_goal=node.xy, probability=self.scores[i])
        if p.settings.frontier_lifecycle.route_probability_floor:
            info['routing_probability'] = p.settings.frontier_lifecycle.routing_probability(self.scores[i])
        return replace(command, info=info)

    def diagnostics(self):
        """No pixels in the recording: the exact input frames are named in the ledger."""
        refreshes = len(self.cluster_counts)
        return {"calls": self.calls, "counts": self.ledger.counts(), "current": self.current,
                "transit_challenges": dict(self.challenge_stats),
                "cluster_refreshes": refreshes,
                "cluster_count_mean": (sum(self.cluster_counts) / refreshes) if refreshes else 0.0,
                "cluster_count_max": max(self.cluster_counts) if refreshes else 0,
                "clustering_ms_mean": (sum(self.clustering_ms) / refreshes) if refreshes else 0.0,
                "clustering_ms_total": float(sum(self.clustering_ms)),
                "nodes": {i: dict(asdict(r), probability=self.scores.get(i)) for i, r in self.ledger.nodes.items()}}
