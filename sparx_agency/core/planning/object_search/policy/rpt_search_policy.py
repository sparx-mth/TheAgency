"""Visual frontier search policy."""
from __future__ import annotations
from dataclasses import asdict, replace
import math
import numpy as np
from sparx_agency.core.planning.object_search.diagnostics import collect_diagnostics
from sparx_agency.core.inference.interfaces import VisualReasoner
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction
from sparx_agency.core.planning.objnav.types.command import NavigationCommand
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError
from sparx_agency.core.planning.object_search.frame_log.episode_frame_log import EpisodeFrameLog
from sparx_agency.core.planning.object_search.frame_log.memory_store import MemoryFrameStore
from sparx_agency.core.planning.object_search.frontier_views.nodes import NodeSettings
from sparx_agency.core.planning.object_search.frontier_views.scoring import PROMPT_VERSION
from sparx_agency.core.planning.object_search.frontier_views.search import FrontierSearch
from sparx_agency.core.planning.object_search.frontier_views.settings import ViewSettings
from sparx_agency.core.planning.planners.common.grid_geometry_2d import line_of_sight_clear
from sparx_agency.core.planning.object_search.exploration.geometric_fallback import GeometricFallback
from sparx_agency.core.planning.object_search.exploration.warmup import rotation_command
from sparx_agency.core.planning.object_search.exploration.frontier_gaps import FrontierGaps
from sparx_agency.core.planning.object_search.settings import RPTSettings
from sparx_agency.core.planning.object_search.perception.cycle import TargetStairCycle
from sparx_agency.core.planning.object_search.perception.target_prompts import target_stair_prompts
from .observed_search_policy import _ObservedSearchPolicy


class RPTSearchPolicy(_ObservedSearchPolicy):
    """ObjectNav with independent visual frontier probabilities, RPT* ordering and observed-floor A*."""

    name = "sparx-rpt-vlm-frontiers"
    variant = "rpt"
    uses_room_loop = False
    suspended_phases = ("warmup", "glance")
    fallback_type = GeometricFallback
    perception_type = TargetStairCycle
    episode_prompts = staticmethod(target_stair_prompts)

    def __init__(self, detector, vlm_client: VisualReasoner, settings=None, segmenter=None, frame_log=None, *, ascent=None):
        settings = settings or RPTSettings()
        settings.validate_frontier_method()
        self.ascent = ascent
        self.native_closing = settings.target_closing.method == 'ascent'
        if self.native_closing and ascent is None:
            raise ValueError('ASCENT requires the pinned native target pipeline')
        if ascent is not None:
            from sparx_agency.core.mapping.detection.ascent_vocabulary import GOALS
            from sparx_agency.core.planning.object_search.closing.ascent_handoff import AscentPerception
            self.perception_type = AscentPerception
            # Recorded post-filter vocabulary only. The two full detector queries belong to the native actor.
            self.episode_prompts = lambda target: GOALS[target.category].split('|')
        settings = replace(settings, target_closing=replace(settings.target_closing, support_surface_resilience=False),
                           doorway_scrape=replace(settings.doorway_scrape, doorways_only=False))
        if frame_log is None:
            frame_log = EpisodeFrameLog(MemoryFrameStore())
        super().__init__(detector, settings, segmenter=segmenter, frame_log=frame_log)
        self.vlm_client = vlm_client

    @property
    def model_client(self):
        return self.vlm_client

    def _begin_search(self):
        configure = getattr(self.detector, "set_episode_prompts", None)
        if configure is not None:
            configure(self.episode_prompts(self.target))
        self.frontier_gaps = FrontierGaps(self.target) if self.settings.frontier_lifecycle.micro_frontier_pruning else None
        self.frontiers = FrontierSearch(self)
        self._spawn_paused = False
        self._retired_by_floor = {}
        self._change_floor(None)

    def _spawn_priority(self, obs):
        pending = self.building.visual_spawn_pending(obs)
        if pending and not self._spawn_paused:
            if self.closing.active:
                self.closing.interrupt_for_spawn(obs)
            self.glances.abort(obs, "stair_spawn")
            self.camera_control.inspection = None
            self.frontiers.release("stair_spawn")
            self.route_memory.clear("stair_spawn")
            self._route = self._goal = None
        elif self._spawn_paused and not pending:
            # A nearby landing can have the same floor id and be within the frame selector's height band.
            old = self.frontiers
            self.frontiers = FrontierSearch(self, first_frame=obs.step, prior_calls=old.calls,
                                            first_id=old.registry.next_id if old.anchored else 0)
            if old.anchored:
                for i, record in old.ledger.nodes.items():
                    old.ledger.retire(i, record.first_step, obs.step, 'spawn_reset')
                self.frontiers.ledger.nodes.update(old.ledger.nodes)
            self._retired_by_floor.clear()
            self._change_floor(obs)
        self._spawn_paused = pending
        return pending

    def _plan(self, observation):
        # The Habitat adapter uses +inf for a clipped far pixel. Don't let another
        # adapter turn saturation into an occupied wall or a measured target.
        far = np.isfinite(observation.depth_m) & (observation.depth_m >= observation.camera.max_depth_m)
        if np.any(far):
            depth = observation.depth_m.copy()
            depth[far] = np.inf
            observation = replace(observation, depth_m=depth)
        return super()._plan(observation)

    def _change_floor(self, observation):
        floor = self.mapping.floor_id
        if floor not in self._retired_by_floor:
            self.warmup_actions = 0
        self._visited_frontiers = self._retired_by_floor.setdefault(floor, [])
        self._goal_bumps = {}
        self._floor_time = 0.0
        self._route = self._goal = self._last_pose = self._blocked_since = None
        self.frontiers.release("floor_reset")
        self.route_memory.clear("floor_reset")

    def _observe_search(self, observation, world):
        try:
            self.frontiers.refresh(observation, world, on_floor=not self.mapping.atlas.in_transition)
            if self.closing.active:
                self.frontiers.release("target_closing")
            elif self.warmup_actions < self.warmup_turns and self.frontiers.target is None:
                self.frontiers.score(observation, world)
        except ObjNavInternalError:
            raise
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            self.frontiers.nodes = {}
            self.frontiers.ledger.observe(observation.step, ())
            self.frontiers.blocked_cells.clear()
            self.frontiers.inventory = None
            self.fallback.record_failure(observation, "frontier_observation", exc)

    def _search(self, observation, world, confirmed):
        command = None if self.native_closing else rotation_command(self, observation)
        if command is not None:
            return command
        if self.frontiers.current is not None:
            return self._explore(observation, world)
        if self.glances.active is not None:
            command = self.glances.continue_look(observation, world)
            if command is not None:
                return command
        if self.building is not None and not self.building.committed:
            inspection = self.building.plan(observation, world)
            if inspection is not None:
                return inspection
        command = self._explore(observation, world)
        if command.info.get("frontier_id") is not None or self._action_owner == "target_closing":
            return command                # a frontier leg, or the closing's last resort: not a walk to glance from
        return self.glances.apply(observation, world, command)

    def _explore(self, observation, world):
        command = self.frontiers.plan(observation, world)
        if command is not None:
            return command
        command = self.fallback.plan(observation, world, reason="no reachable unvisited VLM-scored frontier")
        if command.info.get("kind") == "fallback_hold":
            # Nothing is left to explore. A closing that keeps a last resort for this moment takes the action
            # (the PIGEON closing walks to its best unreliable object; the legacy closing has none).
            last_resort = getattr(self.closing, "exploration_exhausted", None)
            resort = last_resort(observation, world) if last_resort is not None else None
            if resort is not None:
                self._action_owner = "target_closing"
                return resort
        if not self.settings.frontier_lifecycle.softened and command.info.get("kind") == "fallback_hold":
            return NavigationCommand.stop_here(dict(command.info, kind="exploration_exhausted"))
        return command

    def filter_action(self, observation, action):
        if self.native_closing and self.closing.action is not None:
            return action  # Native PointNav and near-range steps are not RPT routes.
        # Direct closing/inspection steps do not always have an A* path. The measured
        # stair/drop exclusion applies to them too. A trail retreat returns to the storey.
        if self._action_owner == "spawn_recovery" and self.building.transition is not None:
            return self.building.filter_action(observation, action)  # measured tread support, not the frozen floor grid
        retreat = self.building and self.building.retreating and not self.closing.active
        if action == DiscreteAction.MOVE_FORWARD and not retreat:
            world, guard = self.last_world, self.floor_guard
            pose, step = observation.pose, self.episode.action_spec.forward_step_m
            start = world.world_to_grid(pose.x, pose.y)
            end = world.world_to_grid(pose.x + step * math.cos(pose.yaw), pose.y + step * math.sin(pose.yaw))
            if (guard.off_plane or self.mapping.atlas.in_transition or not world.in_bounds(*end) or
                    (guard.mask is not None and not line_of_sight_clear(guard.mask, *start, *end))):
                return DiscreteAction.TURN_LEFT
        return action

    def configuration(self):
        config = super().configuration()
        lifecycle = config['adaptation']['frontier_lifecycle']
        if lifecycle['partition'] == 'baseline':
            del lifecycle['partition']  # absence means baseline in pre-existing exact-config locks
        if self.ascent is not None:
            config['segmentation'].update(scope='native single-prompt target and stair boxes',
                                          unmasked_target_box='no fallback: native MobileSAM required')
        if self.native_closing:
            config['segmentation']['depth'] = 'native filtered Lab depth, erosion and Open3D DBSCAN'
        return {**config, "frame_log": self.frame_log.describe(),
                "detector_scope": ('VLFM MP3D post-filter and stair' if self.ascent is not None else
                                   'episode target aliases + stairs'),
                "floor_change_decision": "recover a provisional stair spawn; avoid subsequent flights",
                "perception_fusion": ('ASCENT ObjectPointCloudMap per floor; episode-wide confirmation' if self.native_closing
                                      else 'target-only depth in TargetClosing; RGB-only bearing until depth is valid'),
                "frontier_search": {"nodes": asdict(NodeSettings()),
                                    "views": asdict(self.settings.frontier_lifecycle.limit_views(ViewSettings())),
                                    "lifecycle": dict(lifecycle),
                                    "prompt": PROMPT_VERSION, "valuation": "one independent probability per node"}}

    def episode_info(self):
        warmup = {"actions": self.warmup_actions, "budget": self.warmup_turns, "bound": self.settings.warmup_steps}
        if self.native_closing:
            warmup = {'owner': 'ASCENT', 'actions': self.closing.counts['initialize'], 'frontier_scoring': warmup}
        snapshots = collect_diagnostics(
            frontier_search=self.frontiers, target_closing=self.closing, perception=self.perception,
            exploration_fallback=self.fallback, building=self.building, spawn_floor_guard=self.floor_guard,
            floor_maps=self.mapping, map_changes=self.map_ledger, kinematic=self.kinematic,
            doorway_scrape=self.scrape_guard, doorway_look_down=self.look_down, glances=self.glances,
        )
        return {"method": self.name, "pipeline_variant": self.variant, **snapshots,
                **({"frontier_gaps": dict(self.frontier_gaps.stats)} if self.frontier_gaps is not None else {}),
                "detector_prompts": list(getattr(self.closing, "detector_prompts", None) or self.episode_prompts(self.target)),
                "solver_records": self._solver_records, "plan_calls": self._plan_calls, **self._llm_answer_counts(),
                "warmup": warmup,
                "exploration_metrics": self.telemetry.report(), "route_commitment": dict(self.route_memory.stats),
                "blocked": self._blocked, "goals_retired_by_bumps": self._goals_retired_by_bumps}
