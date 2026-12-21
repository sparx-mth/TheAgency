"""ASCENT target closing on the visual ObjectNav policy's existing approach planner.

Release during observation, or yield the already-integrated frame when the
planner finds no alternate view. An abandoned target needs no release turn.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import math

import numpy as np

from sparx_agency.core.mapping.detection.ascent_vocabulary import GOALS, target_floor
from sparx_agency.core.common.types import normalize_angle
from sparx_agency.core.planning.object_search.closing.ascent_motion import (
    ApproachMotion, PursuitBudget, alternative_view, box_bearing)
from sparx_agency.core.planning.object_search.closing.ascent_observation import observe_boxes, range_visibility
from sparx_agency.core.planning.object_search.closing.ascent_tracks import AscentTracks
from sparx_agency.core.planning.object_search.closing.ascent_verifier import AscentVerifier
from sparx_agency.core.planning.object_search.closing.map_sight import MEMORY_SIGHT_MARGIN_M, map_sight_clear
from sparx_agency.core.planning.object_search.closing.pigeon_handover import take_over
from sparx_agency.core.planning.object_search.closing.pigeon_pursuit import GoalWalk
from sparx_agency.core.planning.object_search.closing.pigeon_settings import PigeonClosingSettings
from sparx_agency.core.planning.objnav.camera_geometry import camera_position_world
from sparx_agency.core.planning.objnav.types.command import NavigationCommand


class AscentClosing:
    method = "ascent"
    timeout_steps = 100
    stop_m = 0.6
    near_m = 1.0
    progress_m = 0.1

    def __init__(self, policy, *, target_only=False):
        if not target_only or getattr(policy, "vlm_client", None) is None:
            raise ValueError("ascent requires the visual RPT agent and its existing VLM client")
        if not policy.settings.segmentation or policy.segmenter is None:
            raise ValueError("ascent requires MobileSAM masks, not box depth")
        if policy.target.category not in GOALS:
            raise ValueError("ascent requires an MP3D household object category")
        self.policy, self.target_only = policy, target_only
        self.threshold = target_floor(policy.target.category)
        self.verifier = AscentVerifier(policy.vlm_client, policy.target.category)
        self.walk = GoalWalk(policy, PigeonClosingSettings(stop_distance_m=self.stop_m))
        self.rng = np.random.default_rng(policy.settings.seed)
        self.floor = policy.mapping.floor_id
        self.banks = {}
        self.processed = -1
        self.observer_xy = None
        self.counts = Counter(dict.fromkeys(("takeovers", "releases", "stops", "timeouts", "unverified", "blind_frames"), 0))
        self.active = self.locked = self.terminal = False
        self.phase, self.failure, self.last_release = "SEARCH", None, None
        self.steps = 0
        self.goal_xy = self.distance = self.track = None
        self.motion = ApproachMotion()
        self.budget = PursuitBudget()
        self.relook = self.view = None
        self.tried_view = False
        self.min_view_step = -1
        self.failed_position = None
        self.trace = {}

    @property
    def bank(self):
        return self.banks[self.floor]

    def forces_last_stop(self, step):
        """Reserve the last legal action even during spawn recovery. O(1)."""
        return step == self.policy.episode.max_steps - 1

    def observe(self, obs):
        if self.processed == obs.step:
            return
        self.processed = obs.step
        self.observer_xy = (float(obs.pose.x), float(obs.pose.y))
        self.trace = {"step": obs.step, "boxes": [], "verification": "not_called", "stop": "not_eligible"}
        if self.forces_last_stop(obs.step):
            self._release("action budget")
            # Own dispatch, not a target claim. Keep phase distinct for historical STOP audits.
            self.active, self.phase = True, "LAST_STEP"
            self.trace.update(takeover="action_budget", stop="last_step_stop")
            self.counts["last_step_stops"] += 1
            return
        if self.policy.mapping.atlas.in_transition:
            self._release('floor transition')
            self.record_skipped(obs, 'floor_transition')
            return
        if self.floor != self.policy.mapping.floor_id:
            self._release("floor changed")
            self.floor = self.policy.mapping.floor_id
        new_floor = self.floor not in self.banks
        if new_floor:
            self.banks[self.floor] = AscentTracks()
        self.bank.expire(obs.step)
        origin = camera_position_world(obs.pose, obs.camera)
        box = observe_boxes(self, obs, origin)
        if new_floor and box is None:
            self.trace["takeover"] = "floor_initialization"  # cache any sighting; leave search its initialization action
            return
        selected = self.bank.choices(origin, obs.step, self.track)
        pause = self.budget.pause(obs.step, self.observer_xy, self.policy.episode.action_spec.forward_step_m,
                                  self.timeout_steps, self.bank.cooldown)
        if pause and not self._terminal_in_reach(selected, obs, origin):
            # Before take_over: repeated offers must not keep clearing the explorer's route.
            self.trace["takeover"] = pause
            self.counts[pause] += int(self.budget.last == obs.step - 1)
            self.counts["yielded_frames"] += 1
            self._release(pause)
            return
        if selected is None:
            self.trace["takeover"] = "no_usable_cloud"
            self.counts["no_usable_cloud_frames"] += 1
            self._release("sighting_gap" if self.track and obs.step - self.track.seen > self.bank.max_gap
                          else "no target cloud")
            if box is not None:
                self._reacquire(obs, box)
            return
        t, xy, distance = selected
        switched = self.track is not None and self.track is not t
        if t is not self.track:
            self._release("switch track" if switched else "depth acquired")
            take_over(self, obs)
            self.track, self.phase = t, "CLOSE"
            t.invalidate()
            self.trace["takeover"] = "switched" if switched else "acquired"
        else:
            self.trace["takeover"] = "retained"
        was_far = self.distance is None or self.distance >= self.near_m
        self.goal_xy, self.distance = xy, distance
        self.steps += 1
        self.motion.arrived()
        self.walk.blocked = self.motion.blocks
        stalled = self.motion.stalled(obs.step, t.id, distance, origin[:2], self.near_m, self.progress_m)
        reason = "close_range" if distance <= self.stop_m else "forward_stall" if stalled else None
        self.trace.update(track_id=t.id, seen=t.seen, prior_forward=self.motion.forward,
                          goal_source=t.cloud.goal_source, range_source=t.cloud.terminal_source,
                          previous_action=getattr(self.motion.last_action, "name", None))
        self._verify(obs, switched, reason, was_far and distance < self.near_m)
        if t.rejected_views >= 2:
            self._reject("rejected_views")
            return
        self.terminal = bool(reason and self.locked)
        if reason:
            self.trace.update(stop=reason, stop_xyz=t.cloud.terminal_xyz, checked_view=t.checked)
            if not self.locked and self.view is None:
                self.trace["stop"] = "veto_unverified"
                self._reject("unverified")
                return
            if self.terminal and t.cloud.terminal_source['step'] != obs.step:
                self._check_memory(obs, t)
                return
        if not self.terminal and pause:
            self._release(pause)
        elif not self.terminal and self.motion.exhaustion() and self.tried_view:
            self._reject(self.motion.exhaustion())

    def _check_memory(self, obs, track):
        """Trust a recent view unless depth or the observed map disagrees. O(points + ray length)."""
        point = track.cloud.terminal_xyz
        visibility = range_visibility(obs, point)
        self.trace['range_visibility'] = visibility
        world = self.policy.last_world
        if visibility == 'contradicted':
            del self.bank.tracks[track.id]
            reason = 'contradicted_memory'
        elif visibility == 'occluded' or (world is not None and not map_sight_clear(
                world, self.observer_xy, point[:2], skip_to_m=MEMORY_SIGHT_MARGIN_M)):
            track.suspend()
            reason = 'occluded_memory'
        else:
            return
        self.trace['stop'] = 'veto_' + reason
        self.counts[reason] += 1
        self._release(reason)

    def _terminal_in_reach(self, selected, obs, origin):
        """A budget limits walking, not verification of a possible immediate STOP. O(1)."""
        if selected is None:
            return False
        t, _, distance = selected
        return distance <= self.stop_m or (t is self.track and self.motion.stalled(
            obs.step, t.id, distance, origin[:2], self.near_m, self.progress_m))

    def _verify(self, obs, switched, terminal_reason, entered_near):
        t = self.track
        # A first far sighting can be verified on the NEXT action even if the detector misses then.
        due = (self.steps > 1 or t.seen < obs.step or switched or terminal_reason) and (
            not t.verified or entered_near or terminal_reason or obs.step - t.checked > self.bank.max_gap)
        displaced = self.failed_position is None or math.dist(t.view_xy, self.failed_position) >= .3
        if due and t.seen != t.checked and t.seen >= self.min_view_step and displaced:
            t.checked, t.score = t.seen, self.verifier.score_view(t.jpeg)
            if t.verified:
                t.confirmed = True
                t.rejected_views = 0
            elif t.score is not None:
                t.confirmed = False
                t.rejected_views += 1
            result = "error" if t.score is None else "accepted" if t.verified else "rejected"
            self.counts["verification_" + result] += 1
            self.trace["verification"] = {"track_id": t.id, "capture_step": t.seen, "bbox": t.bbox,
                                          "stored": t.seen != obs.step, "score": t.score, "result": result}
        self.locked = (t.verified and obs.step - t.checked <= self.bank.max_gap and t.checked >= self.min_view_step
                       and (not terminal_reason or t.checked == t.seen))

    def _reacquire(self, obs, box):
        # One bearing-only look. Neither depth nor a STOP distance is invented. Do not steal
        # the same action back from exploration at the same spot on every subsequent frame.
        spot = self.bank.relook_xy
        if spot is not None and math.dist(spot, self.observer_xy) < self.budget.relook_displacement_m:
            self.trace["relook"] = "cooldown"
            self.counts["stationary_relooks_skipped"] += 1
            return
        self.bank.relook_xy = self.observer_xy
        yaw = box_bearing(obs, box.xyxy)
        turn = self.policy.episode.action_spec.turn_angle_rad
        offset = normalize_angle(yaw - obs.pose.yaw)
        self.relook = yaw if abs(offset) > turn / 2 else obs.pose.yaw + math.copysign(turn, offset)
        self.phase = "RELOOK"
        take_over(self, obs)
        self.counts["box_relooks"] += 1
        self.trace.update(takeover="box_relook", bearing=yaw, bbox=tuple(box.xyxy))

    def plan(self, obs, world):
        if not self.active:
            raise RuntimeError("inactive ascent closing must not own an action")
        if self.phase == "LAST_STEP":
            return NavigationCommand.stop_here(dict(kind="last_step_stop", closing_method=self.method,
                                                    target_confirmed=False, reason="last permitted action"))
        if self.policy.mapping.atlas.in_transition:
            self._release('floor transition during map update')
            return None
        if self.floor != self.policy.mapping.floor_id:
            self._release("floor changed during map update")
            return None
        info = {"closing_method": self.method, "range_m": self.distance, "approach_steps": self.steps,
                "track_id": self.track.id if self.track else None}
        if self.relook is not None:
            return NavigationCommand.hold(final_yaw=normalize_angle(self.relook), info=dict(info, kind="target_box_relook"))
        if self.terminal:
            self.phase = "STOP"
            self.counts["stops"] += 1
            return NavigationCommand.stop_here(dict(info, kind="target_stop", phase=self.phase, gate=self.trace["stop"],
                                                    point_xyz=self.track.cloud.terminal_xyz, verified_view=self.track.checked))
        exhausted = self.motion.exhaustion()
        if exhausted and not self.tried_view:
            self.counts["recovery_" + exhausted] += 1
            self.trace["recovery"] = exhausted
            self.policy.route_memory.clear("target_alternate_view")
            self.policy._route = self.policy._goal = None
            self.walk.reset()
            self.motion = ApproachMotion()
            self.tried_view, self.min_view_step = True, obs.step + 1
            self.failed_position = (obs.pose.x, obs.pose.y)
            self.view = alternative_view(self, obs, world)
            self.track.invalidate()
            self.locked = False
        if self.view is not None:
            view = self.view
            yaw = math.atan2(self.goal_xy[1] - obs.pose.y, self.goal_xy[0] - obs.pose.x)
            command = view.advance(self.walk.target, obs, world, yaw, lambda xy: math.dist(xy, view.origin) >= .3)
            self.trace["viewpoint"] = view.goal
            if command is not None:
                return replace(command, info=dict(command.info, **info))
            self.view = None
            if view.finished != "observed alternative view" or not self.locked:
                self.trace["recovery"] = view.finished
                self._reject("alternate_view_failed")
                return None
        command = self.walk.to_target(obs, world, self.goal_xy, self.distance)
        self.motion.offer(obs, self.track.id, self.distance, self.goal_xy, self.track.cloud.terminal_xyz[:2],
                          command, self.policy.episode.action_spec.turn_angle_rad)
        if command is None:
            self.trace["route"] = "verified_no_route" if self.locked else "unverified_no_route"
            self.counts[self.trace["route"]] += 1
            return NavigationCommand.hold(info=dict(info, kind="target_no_route"))
        self.trace["route"] = "available"
        return replace(command, info=dict(command.info, **info))

    def _reject(self, reason):
        self.counts[reason] += 1
        self.bank.retire(self.track, self.processed, self.observer_xy)
        self._release(reason)

    def _release(self, reason):
        if not self.active:
            return
        self.counts["releases"] += 1
        self.last_release = reason
        self.trace["release"] = {"reason": reason, "track_id": self.track.id if self.track else None}
        self.policy._route = self.policy._goal = None
        self.policy.route_memory.clear("target_released")
        self.walk.reset()
        self.active = self.locked = self.terminal = False
        self.phase, self.steps = "RELEASED", 0
        if self.track is not None:
            self.track.invalidate()
        self.track = self.goal_xy = self.distance = self.relook = self.view = None
        self.tried_view, self.min_view_step = False, -1
        self.failed_position = None
        self.motion = ApproachMotion()

    def interrupt_for_spawn(self, obs):
        self._release("stair spawn recovery")

    def floor_handoff(self, floor, step):
        """Keep rejection memory and the pursuit clock, not positive evidence or a steering plan."""
        self._release("floor transition")
        self.floor, self.min_view_step = floor, step + 1
        self.walk.reset()
        self.motion = ApproachMotion()
        if floor in self.banks:
            self.bank.expire(step)
            for track in self.bank.tracks.values():
                track.invalidate()
                if track.retired_from is None and not track.dormant:
                    track.suspend()

    def record_skipped(self, obs, reason):
        self.trace = {"step": obs.step, "takeover": reason, "verification": "not_called", "stop": "not_eligible"}
        self.counts[reason] += 1

    def note_action(self, action):
        if not self.terminal and self.phase != "LAST_STEP":
            self.budget.charge(self.processed)
            self.counts["pursuit_actions"] += 1
        self.motion.emitted(action)

    def note_blocked(self):
        self.walk.blocked += 1
        self.motion.blocked()
        self.counts["blocked_forward"] += 1

    def diagnostics(self):
        tracks = self.banks[self.floor].tracks.values() if self.floor in self.banks else ()
        t = self.track
        return {"method": self.method, "phase": self.phase, "active": self.active, "locked": self.locked,
                "track_id": t.id if t else None, "floor_id": self.floor, "last_seen_step": t.seen if t else -1,
                "visible": bool(t and t.seen == self.processed), "bbox": t.bbox if t else None,
                "confidence": t.confidence if t else None, "checked_view": t.checked if t else None,
                "goal_xy": self.goal_xy, "range_m": self.distance, "approach_steps": self.steps,
                "pursuit_steps": self.budget.actions, "stationary_steps": self.budget.stationary,
                "failure": self.failure, "last_release": self.last_release, "counts": dict(self.counts),
                "disabled_cells": sum(len(v.cloud.disabled) for v in tracks), "marked_cells": sum(len(v.cloud.marked) for v in tracks),
                "provisional_groups": sum(len(v.cloud.provisional) for v in tracks), "verifier_calls": self.verifier.calls,
                "verifier_errors": self.verifier.errors, "match_score": t.score if t else None, "trace": self.trace.copy()}
