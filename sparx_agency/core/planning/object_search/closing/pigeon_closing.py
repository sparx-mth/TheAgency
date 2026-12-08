"""PIGEON's detection fusion, verification and STOP, behind the policy's closing seam.

The second implementation of the closing the search policy owns
(``closing/factory.py`` selects it; ``TargetClosing`` is the first). It
replicates the perception and terminal behaviour of *PIGEON: VLM-Driven
Object Navigation via Points of Interest Selection* (arXiv 2511.13207;
``pechpo/pigeon`` at ``4640ab7``) and none of its exploration. Each step, in
upstream's order (``planner/vlm_object_planner.py`` ``act``):

1. **Keep the frame** (``pigeon_history``) and **fuse** the target's masked
   boxes into the object memory (``core/mapping/objects/pointcloud_fusion``);
   a suspected object in view is shown to the vision-language model. This
   runs whether or not the closing holds the action.
2. **Decide.** A *reliable* object is walked to at once, whatever the search
   is doing (TARGET). Otherwise, when the search would choose a goal, a
   *suspected* object is looked at again from one of its viewpoints
   (INSPECT). Otherwise the closing holds nothing and the frontier search
   and RPT* have the action.
3. **Stagnation.** A goal the agent gets nowhere with is banned: by geometry
   (``pigeon_goals.GoalProgress``, a 0.5 m point ban) or on the model's word
   (``pigeon_stagnation``, a 3.0 m region ban).
4. **TARGET** heads for the nearest point of the object's cloud and, within
   the stop distance in plan view, calls STOP -- after the final check
   (``pigeon_final_check``) when the object is reliable.
5. **Last resort.** When the search reports that nothing is left to
   explore, the best unreliable object is walked to and stopped at without
   the final check (:meth:`PigeonClosing.exploration_exhausted`).
6. **Last step.** The episode's last allowed action is a STOP.

**Leaving a goal.** A goal with no way to it, a walk that goes nowhere, a
banned place, an object the memory stops believing in or the final check
refuses, a suspect with no viewpoint left: the goal is dropped and the
closing releases the action with one turn in place (``pigeon_handover``);
the search resumes on the next action with nothing of its own changed. The
object stays in the memory unless the final check answered "False".

numpy; Python 3.8 syntax.
"""
from __future__ import annotations

from dataclasses import replace
import math
import zlib
from typing import Any, Dict, Optional, Sequence

import numpy as np

from sparx_agency.core.mapping.objects.pointcloud_fusion.fusion_map import FusedObjectMap
from sparx_agency.core.planning.object_search.closing import pigeon_handover as handover
from sparx_agency.core.planning.object_search.closing.pigeon_final_check import FinalCheck
from sparx_agency.core.planning.object_search.closing.pigeon_frame import (
    floor_grid, frame_cloud, note_sightings, target_detections)
from sparx_agency.core.planning.object_search.closing.pigeon_goals import GoalBans, GoalProgress
from sparx_agency.core.planning.object_search.closing.pigeon_history import FrameHistory
from sparx_agency.core.planning.object_search.closing.pigeon_pursuit import GoalWalk
from sparx_agency.core.planning.object_search.closing.pigeon_settings import PIGEON, PigeonClosingSettings
from sparx_agency.core.planning.object_search.closing.pigeon_stagnation import StagnationJudge
from sparx_agency.core.planning.object_search.closing.pigeon_verifier import ObjectVerifier
from sparx_agency.core.planning.objnav.types.command import NavigationCommand

TARGET, INSPECT, LAST = "target", "inspect", "last_step"
#: Goals given up and replaced within one action, at most.
_MAX_REPLANS = 4


class PigeonClosing:
    """The PIGEON closing for one episode. Built at reset by ``closing/factory.build_closing``."""

    method = PIGEON

    def __init__(self, policy, *, target_only: bool = False) -> None:
        p = self.policy = policy
        self.target_only = target_only
        self.settings = s = PigeonClosingSettings(**p.settings.target_closing.pigeon)
        client, recheck = handover.requirements(p, s)
        self.class_name = handover.class_name(p, s)
        self.detector_prompts = handover.scope_detector(p, s, self.class_name)
        seed = zlib.crc32(("%s/%s" % (p.settings.seed, p.episode.episode_id)).encode("utf-8"))
        self.memory = FusedObjectMap(self.class_name, s.fusion, np.random.default_rng(seed))
        # The prompts name the dataset's own category, as upstream's do (``_vlm_target_name``).
        self.verifier = ObjectVerifier(client, str(p.target.category).replace("|", " or "), self.class_name, s)
        self.history = FrameHistory()
        self.check = FinalCheck(s.final_check, self.history, recheck, self.verifier.final_check, self.class_name)
        self.judge = StagnationJudge(s.stagnation_ban, self.history, self.verifier.should_ban,
                                     np.random.default_rng(seed + 1))
        self.walk = GoalWalk(p, s)
        self.bans = GoalBans(s.ban_radius_m, s.stagnation_ban.region_radius_m)
        self.progress = GoalProgress(s)
        self.active = self.locked = self.last_resort = False
        self._exhausted_frontiers = set()
        self.phase, self.failure, self.mode = "SEARCH", None, None
        self.goal_xy = self.view = self.last_release = None
        # The object walked to (the memory's id); whether it is reliable (its STOP is checked); why a goal was dropped.
        self.pursued, self.checked, self._gave_up = None, False, None
        self.processed = self.started = -1
        self.sightings: Dict[int, Dict[str, Any]] = {}      # object id -> its last detection (step, box, confidence)
        self.counts = dict.fromkeys(handover.COUNTERS, 0)

    def observe(self, obs) -> None:
        if obs.step == self.processed:
            return
        self.processed = int(obs.step)
        self._gave_up = None
        p, s = self.policy, self.settings
        floor_id = p.mapping.floor_id
        self.history.add(obs, floor_id)
        detections = target_detections(p, obs, s.score_threshold)
        if detections is None:
            self.counts["blind_frames"] += 1          # no evidence either way: the memory is not told "not seen"
        elif not detections and not self.memory.objects:
            self.memory.observe_empty(int(obs.step), obs.depth_m.size)
        else:
            world = p.last_world
            self.memory.update(frame_cloud(obs, s.fusion.out_of_range_fraction),
                               [(mask, confidence) for mask, confidence, _ in detections], image_id=int(obs.step),
                               yaw=float(obs.pose.yaw), floor=None if world is None else floor_grid(p, obs, world),
                               floor_id=floor_id, confirm=self._confirm)
            note_sightings(self.sightings, detections, self.memory.records, obs.step)
        self._decide(obs)
        goal = self.goal_xy if self.mode == TARGET else self.view[1] if self.mode == INSPECT else None
        reason = self.judge.judge(obs, p.last_world, goal, self.mode == INSPECT, floor_id)
        if reason is not None:                         # the model's word, or nothing ever saw the goal: a region ban
            self.counts["regions_banned"] += int(self.bans.ban_region(goal, reason, int(obs.step)))
            self._gave_up = self.last_release = reason
            self.walk.reset()
            self.progress.reset()
            self._decide(obs)

    def _confirm(self, image_ids: Sequence[int], multiview: bool) -> Optional[str]:
        images = [self.history.rgb(i) for i in image_ids]
        return self.verifier.confirm([image for image in images if image is not None], multiview)

    def forces_last_stop(self, step):
        return self.settings.stop_on_last_step and step >= self.policy.episode.max_steps - 1

    def _decide(self, obs) -> None:
        """Choose what the closing does from here: walk to an object, look at a suspect, or nothing."""
        p, s = self.policy, self.settings
        agent, floor_id = (float(obs.pose.x), float(obs.pose.y)), p.mapping.floor_id
        mode = goal = view = None
        reliable = self.memory.has_object(floor_id)
        if self.last_resort and not reliable and p.frontiers._candidates(obs, p.last_world).keys() - self._exhausted_frontiers:
            self.last_resort = False
            self._gave_up = "a new frontier is available"
        if self.forces_last_stop(obs.step):
            mode = LAST
        elif reliable or (self.last_resort and self.mode == TARGET):     # a reliable object pre-empts everything
            goal = self._target_goal(agent, floor_id, fallback=not reliable)
            mode = None if goal is None else TARGET
        if mode is None and (self.mode == INSPECT or self.last_resort
                             or handover.search_needs_goal(p, agent, s.goal_choice_range_m)):
            views = [(obj, v) for obj, v in self.memory.suspected_views(floor_id) if not self.bans.is_banned(v)]
            if views:                                   # the viewpoint in force is kept; else the nearest offered
                kept = [(obj, v) for obj, v in views if self.view is not None and obj.id == self.view[0].id
                        and np.allclose(v, self.view[1])]
                mode, view = INSPECT, (kept or [min(views, key=lambda ov: math.dist(agent, ov[1]))])[0]
        if mode is None and self.last_resort:           # nothing to look at either: the best unreliable object
            goal = self._target_goal(agent, floor_id, fallback=True)
            mode = None if goal is None else TARGET
        if mode is None:
            if self.active:
                handover.release(self, obs, self._gave_up or (
                    "the target is no longer believed in or lies in a banned place" if self.mode == TARGET
                    else "no viewpoint is left to look from"))
            self.mode = self.goal_xy = self.view = None
            self.locked = self.last_resort = False
            return
        if not self.active:
            handover.take_over(self, obs)
        pursued = self.memory.goal.object_id if mode == TARGET else None
        if mode != self.mode or (mode == TARGET and pursued != self.pursued):
            self.walk.reset()
            self.progress.reset()
            if mode == TARGET:
                self.started = int(obs.step)
                self.counts["locks"] += 1
        self.pursued, self.checked = pursued, mode == TARGET and reliable
        self.mode, self.goal_xy, self.view = mode, goal, view
        self.locked = mode == TARGET
        self.phase = {TARGET: "CLOSE", INSPECT: "VERIFY", LAST: "STOP"}[mode]

    def _target_goal(self, agent, floor_id, fallback: bool):
        xy = self.memory.navigation_goal(agent, floor_id, fallback=fallback)
        return None if xy is None or self.bans.is_banned(xy) else (float(xy[0]), float(xy[1]))

    def plan(self, obs, world) -> NavigationCommand:
        if self.failure:
            self.fail(self.failure)
        agent = (float(obs.pose.x), float(obs.pose.y))
        for _ in range(_MAX_REPLANS):                     # a goal given up on this action is replaced on it
            if self.mode == LAST:
                return handover.last_step_stop(self)
            if self.mode == TARGET:
                command = self._pursue(obs, world, agent)
            elif self.mode == INSPECT:
                command = self._inspect(obs, world, agent)
            else:
                break
            if command is not None:
                return command
            self._decide(obs)
        if self.active:
            handover.release(self, obs, self._gave_up or "no goal could be reached")
        return handover.release_turn(self, obs)

    def _pursue(self, obs, world, agent) -> Optional[NavigationCommand]:
        s, goal = self.settings, self.goal_xy
        distance = math.dist(agent, goal)
        info = {"target_confirmed": self.checked, "persistent_lock": True, "range_m": distance, "phase": self.phase,
                "target_visible": self.sighting().get("step") == obs.step, "closing_method": PIGEON,
                "last_resort": self.last_resort and not self.checked}
        if self.progress.stagnant(agent, goal):
            return self._give_up(obs, goal, "stagnation: back where it stood %d steps ago" % s.stagnation_window)
        if distance <= s.stop_distance_m:
            if self.checked and s.final_check.enabled and not self.check.allows_stop(obs.step, self.memory, self.pursued):
                # Upstream's fallback: back to the search with one turn; this action is not re-decided.
                self.counts["stops_vetoed"] += 1
                handover.release(self, obs, "the final check did not let the STOP through (%s)"
                                 % self.check.records[-1]["result"])
                return handover.release_turn(self, obs)
            return handover.target_stop(self, info, distance)
        command = self.walk.to_target(obs, world, goal, distance)
        if command is None:
            return self._give_up(obs, goal, "no route and no free step toward the target")
        return replace(command, camera_pitch=0.0, info=dict(command.info, **info))

    def _inspect(self, obs, world, agent) -> Optional[NavigationCommand]:
        fusion = self.settings.fusion
        obj, view = self.view
        info = {"target_confirmed": False, "persistent_lock": False, "phase": self.phase, "closing_method": PIGEON,
                "suspect_id": int(obj.id), "range_m": math.dist(agent, view)}
        if self.progress.stagnant(agent, view):
            return self._give_up(obs, view, "stagnation on the way to a viewpoint", view=True)
        if info["range_m"] <= fusion.view_arrival_m and obj.center is not None:
            command = self.walk.face(obs, obj.center[:2], fusion.view_alignment_rad)
            if command is None:      # there and facing it, yet the memory did not count the visit: the view is gone
                return self._give_up(obs, view, "the viewpoint is no longer standing floor", view=True, ban=False)
        else:
            command = self.walk.to_viewpoint(obs, world, view)
            if command is None:
                return self._give_up(obs, view, "no route to the viewpoint", view=True)
        return replace(command, camera_pitch=0.0, info=dict(command.info, **info))

    def _give_up(self, obs, xy, why: str, view: bool = False, ban: bool = True) -> None:
        """Drop the goal in force (banning its place unless told not to); the caller then decides anew."""
        if view:
            self.memory.mark_view_inaccessible(xy)
            self.counts["views_given_up"] += 1
        if ban and self.bans.ban(xy, why, int(obs.step)):
            self.counts["goals_banned"] += 1
        self._gave_up = self.last_release = why
        self.walk.reset()
        self.progress.reset()
        return None

    def exploration_exhausted(self, obs, world) -> Optional[NavigationCommand]:
        """The search has nowhere left to go: this action when the closing has a last resort, else None.

        Upstream's ``no_frontier_no_target`` (``planner/vlm_fusion_planner.py`` lines 67-88): a suspect's
        viewpoint if one is left, else the best unreliable object, stopped at without the final check.
        """
        if not self.settings.no_frontier_fallback or self.active:
            return None
        self._exhausted_frontiers = set(self.policy.frontiers._candidates(obs, world))
        self.last_resort = True
        self._decide(obs)
        if not self.active:
            return None
        self.counts["last_resorts"] += 1
        return self.plan(obs, world)

    def note_action(self, action) -> None:
        """The action the agent took on the closing's command (nothing is counted on it)."""

    def note_blocked(self) -> None:
        """The simulator refused the last forward step."""
        self.walk.blocked += 1
        self.counts["blocked_steps"] += 1

    def interrupt_for_spawn(self, obs) -> None:
        """Hand the action back for a stair-spawn recovery without giving anything up."""
        handover.release(self, obs, "recovering provisional stair spawn")

    def refuses_far_candidate(self, obs, xy) -> bool:
        """The room policy's legacy pursuit asks; this closing keeps no rejection memory beyond its bans."""
        return self.bans.is_banned(xy)

    def fail(self, reason: str) -> None:
        self.phase, self.failure = "FAILED", reason
        raise RuntimeError("Target closing failed (exploration remains locked): " + reason)

    def sighting(self) -> Dict[str, Any]:
        return self.sightings.get(self.pursued, {}) if self.pursued is not None else {}

    def diagnostics(self) -> Dict[str, Any]:
        return handover.diagnostics(self)
