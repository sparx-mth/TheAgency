"""Single-observation visual storey owner. The building remains a physical facade, not a room planner."""
from __future__ import annotations

from collections import Counter
import math

from sparx_agency.core.planning.object_search.exploration.path_glances import GlanceScheduler
from sparx_agency.core.planning.object_search.frontier_views.search import FrontierSearch
from sparx_agency.core.planning.object_search.navigation.doorway_look_down import BottleneckLookDown
from sparx_agency.core.planning.object_search.navigation.kinematic_follower import KinematicFollower
from sparx_agency.core.planning.object_search.navigation.scrape_guard import DoorwayScrapeGuard
from sparx_agency.core.planning.object_search.perception.stair_semantics import (
    EvidenceGrid, StairPerception, geometry_observation)
from sparx_agency.core.planning.object_search.world_model.stair_terrain import StairTerrain
from sparx_agency.core.planning.object_search.world_model.standing_floor import standing_floor
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction
from sparx_agency.core.planning.objnav.types.command import NavigationCommand
from sparx_agency.core.planning.planners.common.grid_geometry_2d import line_of_sight_clear
from .action_budget import ActionBudget, angle
from .diagnostics import MultiFloorDiagnostics
from .floor_history import FloorHistory
from .floor_potential import FloorExplorationEstimator
from .floor_progress import FloorProgress
from .portal_registry import PortalRegistry
from .records import EpisodeState
from .visual_approach import PortalApproach
from .visual_review import FloorReviews
from .visual_transaction import VisualTransaction


def check_inputs(policy):
    camera, spec = policy.episode.camera, policy.episode.action_spec
    k = camera.intrinsics
    if (not spec.has_camera_tilt or not policy.sight_settings.enabled
            or (k.width, k.height) != (640, 480) or not math.isclose(2 * math.atan(320 / k.fx), math.radians(79),
                                                                    abs_tol=1e-6)
            or (camera.height_m, camera.min_depth_m, camera.max_depth_m) != (.88, .5, 5.)
            or (spec.forward_step_m, spec.turn_angle_deg, spec.tilt_angle_deg, spec.min_pitch_deg,
                spec.max_pitch_deg) != (.25, 30., 30., -30., 60.)):
        raise ValueError("visual_multifloor/v1 requires MP3D RGB-D, sight ledger and six-action tilt specification")


class VisualFloorCoordinator:
    def __init__(self, policy):
        check_inputs(policy)
        self.policy, self.settings = policy, policy.settings.visual_multifloor
        self.active = self.settings.mode == "active"
        self.state = EpisodeState(policy.episode.max_steps)
        self.budget = ActionBudget(self.state, policy.episode.action_spec.forward_step_m,
                                   self.settings, policy.settings.multifloor)
        self.history = FloorHistory(self.state, self.settings)
        self.estimator = FloorExplorationEstimator(self.settings.estimator, self.budget.stride,
                                                   geometric=self.settings.strategy == "geometric")
        self.progress = self.snapshot = self.estimate = None
        self.perception = self.registry = None
        self.archived, self.searches = {}, {}
        self.motion = VisualTransaction(self)
        self.diagnostics = MultiFloorDiagnostics(self)
        self.reviews = FloorReviews(self)
        self.approaches, self.approach = [], None
        self.survey, self.surveyed = None, set()
        self.dispatched_step = -1
        self.cross_level_cue = None
        self.last_frame = self.last_action = self.stop_reason = self.proposed = None
        self.last_blocked = -1
        self.blocks, self.turns = Counter(), Counter()
        if self.active:
            policy.mapping.atlas.floor_eligible = self._eligible_floor
            policy.frontiers.frame_filter = self.history.admissible
        else:
            cfg = policy.settings
            self.shadow_terrain = StairTerrain(cfg.multifloor, cfg.map_resolution_m, cfg.body_radius_m,
                                               cfg.body_height_m, cfg.depth_stride)

    def _eligible_floor(self, floor):
        if self.history.floors:
            return floor in self.history.floors
        # The synthetic spawn origin must not absorb a verified first landing.
        t = self.policy.building.transition
        return not t or t.retreat_path is not None

    def _perceive(self, obs, tx):
        p, s = self.policy, self.state
        if self.perception is None:
            size = p.settings.map_size_m
            origin = (obs.pose.x - size / 2, obs.pose.y - size / 2)
            n = int(round(size / self.settings.inspection.grid_m))
            grid = EvidenceGrid(origin, n, n, self.settings.inspection.grid_m)
            self.perception = StairPerception(p.stair_segmenter, p.stair_sam, grid,
                                              p.settings.body_radius_m, self.settings.inspection)
            self.registry = PortalRegistry(s, grid, self.settings)
        atlas = p.mapping.atlas
        plane = atlas.elevation_m if atlas.floors else obs.pose.z
        return self.perception.observe(obs, p.perception, s.active_floor, s.visit_epoch, plane,
                                       committed_sign=tx.direction if tx else None)

    def _tag(self, record, kind):
        answered = (self.policy.perception.step == record.step
                    and not {"failed", "skipped"}.intersection(self.policy.perception.detector_evidence))
        self.last_frame = self.history.tag(record, kind, answered)

    def shadow_frame(self, obs, world):
        """Observe the off policy's single extraction. Nothing is projected back into its control state."""
        if self.last_frame is not None and self.last_frame.step == obs.step:
            return
        p, s = self.policy, self.state
        self.budget.check(obs.step)
        records = p.frame_log.records
        record = records[next(reversed(records))]
        b = p.building
        if p.closing.forces_last_stop(obs.step):
            self._tag(record, "handoff")
            self.budget_phase, s.phase = s.phase, "LAST_STEP"
            return
        frozen = b.traversing or p._spawn_paused or p.mapping.integrated_step != obs.step
        if not frozen and b.storey_confirmed and s.active_floor != p.mapping.floor_id:
            self._begin_floor(obs)
            self.reviews.reset()
        evidence = self._perceive(obs, b.transition)
        if frozen or s.active_floor is None:
            self._tag(record, "flight" if b.traversing else "provisional")
            s.phase = "SPAWN_RECOVERY" if frozen else "PROVISIONAL"
            s.pending_vote = self.snapshot = None
            return
        self._tag(record, "stable")
        plane = p.mapping.atlas.elevation_m
        self.shadow_terrain.update(geometry_observation(obs), p.last_observed_world, plane)
        self.registry.observe(obs, plane, evidence, self.shadow_terrain)
        self.reviews.observe(obs, world)
        s.phase = "TARGET_CLOSING" if p.closing.active else (
            "INITIALIZE" if p.warmup_actions < p.warmup_turns else "SEARCH")
        p.frontiers.review = self._shadow_review

    def _shadow_review(self, obs, world, trigger):
        try:
            self.reviews.evaluate(obs, world, trigger)
        except ObjNavInternalError:
            raise
        except (ArithmeticError, ValueError, RuntimeError) as exc:
            # A counterfactual failure must never select the real policy's geometric fallback.
            self.diagnostics.errors[type(exc).__name__] += 1
            self.diagnostics.events.append(dict(step=obs.step, event="invalid_snapshot", error=type(exc).__name__))
            self.reviews.gate.reset()
        return None

    def release(self, obs, reason):
        p = self.policy
        self.state.pending_vote = self.motion.token = None
        p.frontiers.release(reason)
        p.route_memory.clear(reason)
        p._route = p._goal = None
        p.kinematic.invalidate(reason)
        p.glances.abort(obs, reason)
        p.camera_control.inspection = p.camera_control.bottleneck_pitch_deg = p.camera_control.terrain_pitch = None
        p.camera_control.portal_pitch_deg = None
        self.survey = None
        if self.progress:
            self.progress.finish_attempt("interrupted")

    def _begin_floor(self, obs):
        p = self.policy
        floor = self.history.bind(p.mapping.floor_id, p.mapping.atlas.elevation_m, obs.step)
        self.progress = FloorProgress(self.state, floor, self.settings.estimator)
        self.reviews.reset()
        self.state.phase = "INITIALIZE"
        if self.active:
            p.frontiers.first_frame = obs.step
            p.frontiers.frame_filter = self.history.admissible
            p.frontiers.review = self.arbitrate
            p.floor_guard.rebase(obs, floor.floor_id, floor.elevation_m, "first supported storey")

    def _project(self):
        b = self.policy.building
        old = {p["id"]: p for p in b.portals if p.get("visual")}
        portals = []
        for portal in self.registry.portals.values():
            if portal.path and portal.measured_entry is not None:
                record = dict(self.registry.projection(portal), visual=True)
                if "capsule_radius_cells" in old.get(portal.id, {}):
                    record["capsule_radius_cells"] = old[portal.id]["capsule_radius_cells"]
                portals.append(record)
        b.portals = portals

    def _restart_search(self, obs, tx):
        p, s = self.policy, self.state
        old = p.frontiers
        self.archived[s.visit_epoch - 1] = old.diagnostics()
        s.next_node_id = max(s.next_node_id, old.registry.next_id)
        if tx.kind != "spawn":
            self.searches[tx.source_id] = old
        if tx.kind == "return":
            p.frontiers = self.searches[s.active_floor]
            p.frontiers.resume_visit(obs.step + 1, old.calls, s.next_node_id)
        else:
            p.frontiers = FrontierSearch(p, first_frame=obs.step + 1, prior_calls=old.calls, first_id=s.next_node_id)
        p.frontiers.frame_filter = self.history.admissible
        p.frontiers.review = self.arbitrate
        p._change_floor(obs)
        p.warmup_actions, p._warmup_pending = 0, True
        self.progress = FloorProgress(s, self.history.floors[s.active_floor], self.settings.estimator)

    def handoff(self, obs, tx, retreat):
        p, s, b = self.policy, self.state, self.policy.building
        self.release(obs, "verified_handoff")
        if not retreat:
            self._restart_search(obs, tx)
        else:
            p.frontiers.retry_after.clear()
            p.frontiers.reviewed.clear()
            p.frontiers.review_after = 0
        p._route = p._goal = p._blocked_since = p._last_pose = p._navigation_cost_cache = None
        p._goal_bumps.clear()
        p._spawn_paused = False
        for planner in (p.planner, p.squeeze_planner, p.standing_retry_planner):
            planner.invalidate_cache()
        p.fallback.release_floor()
        p.kinematic = KinematicFollower(p, p.settings.kinematic)
        p.scrape_guard = DoorwayScrapeGuard(p, p.settings.doorway_scrape)
        p.look_down = BottleneckLookDown(p, p.settings.doorway_look_down)
        p.glances = GlanceScheduler(p, p.glance_settings)
        p.closing.floor_handoff(b.floor_id, obs.step)
        b.terrain = StairTerrain(b.params, p.settings.map_resolution_m, p.settings.body_radius_m,
                                 p.settings.body_height_m, p.settings.depth_stride)
        p.mapping.atlas.plateau_observer = b.terrain.plateau_area
        if not retreat:
            p.floor_guard.rebase(obs, b.floor_id, p.mapping.atlas.elevation_m, "verified floor exit")
        self._project()
        p.last_world = p.mapping.worlds.get(b.floor_id)
        p.last_observed_world = None
        self.snapshot = self.estimate = None
        self.reviews.reset()
        s.phase, p._action_owner = "HANDOFF", "handoff"
        return NavigationCommand.hold(final_yaw=obs.pose.yaw + p.episode.action_spec.turn_angle_rad,
                                      info=dict(kind="handoff", source=tx.source_id, destination=tx.destination_id))

    def _frozen(self, obs, record):
        p, b, tx = self.policy, self.policy.building, self.state.transaction
        p.closing._release("floor transition")
        p.closing.record_skipped(obs, "floor_transition")
        t = b.transition
        p.mapping.update(obs, integrate=False, arrival_allowed=t.arrival_allowed)
        if not p.mapping.atlas.in_transition:
            self._tag(record, "handoff")
            return self.motion.settle(obs)
        self._tag(record, "retreat" if tx.retreat_step is not None else "flight")
        return self.motion.plan(obs)

    def _spawn(self, obs, record):
        p, b = self.policy, self.policy.building
        self._tag(record, "provisional")
        p.closing.record_skipped(obs, "spawn_priority")
        world = p.mapping.update(obs, integrate=False, arrival_allowed=False)
        p.last_world = world
        p._action_owner, self.state.phase = "spawn_recovery", "SPAWN_RECOVERY"
        command = b.visual_spawn_command(obs)
        if b.transition:
            self.motion.spawn(obs)
            p._action_owner = "flight"
        if command.stop:
            return self.motion.halt("spawn_recovery_exhausted")
        return command

    def _safe_target(self, obs, world):
        p = self.policy
        c, mask = p.closing, p.floor_guard.mask
        if not c.active or c.track is None:
            return True
        point = c.track.cloud.terminal_xyz
        z = point[2] - p.mapping.atlas.elevation_m
        if (not -.12 <= z <= p.settings.multifloor.min_floor_separation_m + obs.camera.height_m
                or c.track.seen < self.progress.floor.entry_step):
            return False
        start = world.world_to_grid(obs.pose.x, obs.pose.y)
        support = None
        for xy in (point[:2], c.goal_xy):
            cell = world.world_to_grid(*xy)
            if not world.in_bounds(*cell) or mask is not None and not line_of_sight_clear(mask, *start, *cell):
                return False
            terrain = p.building.terrain
            x, y = terrain.world.world_to_grid(*xy)
            if terrain.world.in_bounds(x, y):
                level = terrain.measured_heights[y, x]
                separated = math.isfinite(level) and abs(level - p.mapping.atlas.elevation_m) > p.settings.floor_plane_bound_m
                if separated and abs(level - p.mapping.atlas.elevation_m) >= p.settings.multifloor.min_floor_separation_m:
                    return False
                if separated or c.terminal or z >= p.settings.multifloor.min_floor_separation_m:
                    support = support or standing_floor(world, obs.pose.position()[:2], p.settings.body_radius_m)
                    stand = support.nearest(xy, c.near_m)
                    if stand is None:
                        return False
                    end = world.world_to_grid(*stand)
                    if mask is not None and not line_of_sight_clear(mask, *end, *cell):
                        return False
        return True

    def _stable(self, obs, record, evidence):
        p, b, s = self.policy, self.policy.building, self.state
        confirmed = s.active_floor is not None
        kind = "stable" if confirmed else "provisional"
        if self.approach is not None:
            kind = "inspection" if self.approach.inspecting else "approach"
        self._tag(record, kind)
        if confirmed:
            self.registry.observe(obs, p.mapping.atlas.elevation_m, evidence, b.terrain)
            self._project()
            p.closing.observe(obs)
        else:
            p.closing.record_skipped(obs, "provisional")
        try:
            world = p.mapping.update(obs, arrival_allowed=False)
        except ValueError as exc:
            p.fallback.record_failure(obs, "mapping", exc)
            self.snapshot = self.estimate = s.pending_vote = None
            p.closing._release("map unavailable")
            return self.motion.halt("map_unavailable")
        world = p._confine(geometry_observation(obs), world)
        p.last_world = world
        b.observe(obs)
        if p.mapping.atlas.in_transition or confirmed and p.mapping.floor_id != s.active_floor:
            p.closing._release("unplanned departure")
            self.motion.accidental(obs)
            return self.motion.plan(obs)
        if confirmed:
            self.progress.floor.elevation_m = p.mapping.atlas.elevation_m
        if not self._safe_target(obs, world):
            point = p.closing.track.cloud.terminal_xyz
            self.cross_level_cue = obs.step
            self.diagnostics.events.append(dict(step=obs.step, event="target_across_flight",
                                                heading=math.atan2(point[1] - obs.pose.y, point[0] - obs.pose.x)))
            p.closing.track.suspend()
            p.closing._release("protected_flight")
        p.sight.observe(obs, world)
        p.telemetry.observe(obs, world, p.mapping.floor_id)
        p._observe_search(obs, world)
        if confirmed:
            self.reviews.observe(obs, world)
        if self.reviews.target():
            if self.approach is not None:
                self.approach.finish(obs, "local_target")
            if self.survey is not None:
                self.survey = p.camera_control.inspection = None
        if p.closing.active:
            s.pending_vote = self.motion.token = None
            s.phase, p._action_owner = "TARGET_CLOSING", "target_closing"
            command = p.closing.plan(obs, world)
            if command is not None:
                if command.stop:
                    s.phase = "TARGET_STOP"
                return command
            p._action_owner = "search"
        s.phase = ("PROVISIONAL" if not confirmed else
                   "INITIALIZE" if p.warmup_actions < p.warmup_turns else "SEARCH")
        if self.approach is not None:
            return self.approach.plan(obs, world)
        if self.survey is not None:
            command = self._survey(obs, world)
            if command is not None:
                return command
        return p._decision_with_fallback(obs, world, False)

    def arbitrate(self, obs, world, trigger):
        """The frontier, empty inventory and fallback all see the same single decision."""
        if (not self.active or self.dispatched_step == obs.step or self.state.active_floor is None
                or self.budget.remaining() <= 1 or self.state.transaction):
            return None
        decision = self.reviews.evaluate(obs, world, trigger)
        if not decision:
            return None
        if decision.action in ("INSPECT", "SWITCH"):
            self.dispatched_step = obs.step
            self.release(obs, "portal_selected")
            self.state.selected_portal = decision.portal_id
            self.approach = PortalApproach(self, obs, decision)
            return self.approach.plan(obs, world)
        if (trigger in ("empty", "fallback_hold") and self.reviews.gate.survey_due
                and self.progress.floor.search_actions >= self.settings.scheduler.min_dwell
                and not decision.vote_count):
            return self._survey(obs, world)
        return None

    def _survey(self, obs, world):
        p, reviews = self.policy, self.reviews
        if self.survey is None:
            key = (self.state.visit_epoch, round(obs.pose.x * 2), round(obs.pose.y * 2),
                   tuple(sorted(reviews.last_keys)))
            if key in self.surveyed:
                return None
            self.surveyed.add(key)
            self.dispatched_step = obs.step
            opportunities = {k: g.high_gain for g in self.estimate.opportunities for k in g.member_keys}
            options = [b for b in self.snapshot.bids if b.source == "squeeze" and b.admissible and b.key in opportunities]
            chosen = min(options, key=lambda b: (-opportunities[b.key], b.d_m, b.key), default=None)
            view = reviews.residual_view(obs, world) if not chosen else None
            self.survey = dict(start=obs.step, answered=0, seen=self.progress.floor.ever_inspected,
                               goal=chosen.xy if chosen else view[0] if view else None, squeeze=bool(chosen),
                               yaw=view[1] if view else None)
            if not chosen and not view:
                p.camera_control.begin_inspection(obs, self.state.active_floor, reason="footing")
        survey = self.survey
        elapsed = obs.step - survey["start"]
        survey["answered"] += int(self.last_frame.detector_answered and self.reviews.services())
        goal = survey["goal"]
        changed = self.reviews.trigger in ("inventory_change", "opportunity_change", "area_change", "portal_confirmed")
        if changed and elapsed:
            self.survey = p.camera_control.inspection = None
            reviews.gate.reset()
            return None
        budget = self.settings.scheduler.survey_actions
        if elapsed < budget:
            p._action_owner = "survey"
            if goal and math.dist(goal, obs.pose.position()[:2]) > p.converter_params.goal_tolerance_m:
                planner = p.squeeze_planner if survey["squeeze"] else p.planner
                command = p._navigate(obs, world, goal, "survey", planner=planner, retire=False, exact_goal=True)
                if command is not None:
                    return command
                survey["goal"] = None
            if survey["yaw"] is not None:
                if angle(obs.pose.yaw, survey["yaw"]) > p.episode.action_spec.turn_angle_rad / 2 + 1e-9:
                    return NavigationCommand.hold(final_yaw=survey["yaw"], info=dict(kind="survey_view"))
                survey["yaw"] = None
            command = p.camera_control.inspection_command(obs)
            if command is not None:
                return command
            if elapsed < min(budget, p.rotation_turns()):
                return NavigationCommand.hold(final_yaw=obs.pose.yaw + p.episode.action_spec.turn_angle_rad,
                                              info=dict(kind="floor_survey"))
        self.survey = p.camera_control.inspection = None
        p._action_owner = "search"
        reviews.revision += 1
        reviews.survey_step = obs.step
        reviews.survey_answered = survey["answered"] >= 2
        reviews.no_residual_view = reviews.residual_view(obs, world) is None
        reviews.trigger = "survey_completed"
        p.building.events.append(dict(action=obs.step, event="survey_completed", actions=elapsed,
                                      answered=survey["answered"], inspected_m2=world.resolution ** 2 *
                                      len(self.progress.floor.ever_inspected - survey["seen"])))
        return None

    def exhausted(self, obs, world, command):
        choice = self.arbitrate(obs, world, "fallback_hold")
        if choice:
            return choice
        gate = self.reviews.gate
        if (gate and gate.exhausted and self.reviews.last_step == obs.step
                and self.progress.floor.search_actions >= self.settings.scheduler.min_dwell
                and not self.state.pending_vote and self.reviews.decision.action == "STAY"):
            return NavigationCommand.stop_here(dict(command.info, kind="exploration_exhausted", target_confirmed=False))
        return command

    def plan(self, obs):
        p, b, s = self.policy, self.policy.building, self.state
        self.budget.check(obs.step)
        record = p.frame_log.add(obs)
        if p.closing.forces_last_stop(obs.step):
            self._tag(record, "flight" if s.transaction else "handoff")
            self.budget_phase = s.phase
            p.closing.observe(obs)
            p._action_owner, s.phase = "last_step", "LAST_STEP"
            return p.closing.plan(obs, p.last_world)
        b.semantic_stair_hint = b.stair_hint_pending = False
        p.perception.observe(obs)
        evidence = self._perceive(obs, s.transaction)
        try:
            b.prepare_observation(geometry_observation(obs))
        except ObjNavInternalError:
            raise
        except (ArithmeticError, ValueError, RuntimeError) as exc:
            if s.transaction is None:
                raise
            # No new support graph: there is no safe physical instruction, even for retreat.
            self._tag(record, "retreat" if s.transaction.retreat_step is not None else "flight")
            p.closing.record_skipped(obs, "support_failure")
            p.mapping.update(obs, integrate=False, arrival_allowed=False)
            b.events.append(dict(action=obs.step, event="support_failure", error=type(exc).__name__))
            return self.motion.halt("support_failure")
        if s.transaction is not None:
            return self._frozen(obs, record)
        if s.active_floor is None:
            if p._spawn_priority(obs):
                return self._spawn(obs, record)
            if b.storey_confirmed:
                self._begin_floor(obs)
        else:
            guard, atlas = p.floor_guard, p.mapping.atlas
            if (atlas.in_transition or abs(obs.pose.z - atlas.elevation_m) > b.params.departure_m
                    or abs(obs.pose.z - guard.spawn_z) > guard.bound_m):
                if self.approach is not None:
                    self.approach.finish(obs, "unauthorized_departure")
                self.motion.accidental(obs)
                return self._frozen(obs, record)
        return self._stable(obs, record, evidence)

    def notify_action(self, obs, action):
        owner, s = self.policy._action_owner, self.state
        if not self.budget.charge(obs.step, owner, action):
            return
        s.owner, self.last_action = owner, action
        tx = s.transaction
        if action == DiscreteAction.STOP:
            self.stop_reason = self.policy._decision_command.info["kind"]
            return
        if tx is not None:
            tx.phase_counts[s.phase] = tx.phase_counts.get(s.phase, 0) + 1
            if action in (DiscreteAction.TURN_LEFT, DiscreteAction.TURN_RIGHT):
                self.turns[tx.commit_step] += 1
            return
        if self.progress is not None and owner != "handoff":
            if self.approach is not None:
                self.approach.charge(action)
            if owner == "warmup":
                self.progress.floor.orientation_actions += 1
            if owner == "target_closing" and self.policy.closing.track and self.progress.floor.first_target_step is None:
                self.progress.floor.first_target_step = obs.step
            if owner == "search":
                self.reviews.adopted(obs)
            self.progress.charge(obs.step, owner, action)
        if owner == "handoff" and action in (DiscreteAction.TURN_LEFT, DiscreteAction.TURN_RIGHT):
            self.policy.warmup_actions = min(self.policy.warmup_turns, self.policy.warmup_actions + 1)
            self.policy._warmup_xy = (obs.pose.x, obs.pose.y)

    def blocked(self, obs):
        if self.last_blocked == obs.step or self.last_action != DiscreteAction.MOVE_FORWARD:
            return True
        self.last_blocked = obs.step
        if self.state.transaction is not None:
            self.motion.blocked(obs)
            self.blocks[self.state.transaction.commit_step] += 1
            return True
        if self.approach is not None:
            self.approach.blocks += 1
        if self.progress and self.state.owner in ("search", "glance", "survey"):
            self.progress.refused()
        return False
