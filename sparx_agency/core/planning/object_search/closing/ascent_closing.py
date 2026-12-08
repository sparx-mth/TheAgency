"""ASCENT target closing on the visual ObjectNav policy's existing approach planner.

All release decisions happen in observe(), before the policy selects its
action owner. An abandoned target therefore consumes no exploration action.
"""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from sparx_agency.core.mapping.detection.ascent_vocabulary import GOALS, target_floor
from sparx_agency.core.mapping.objects.ascent_cloud import AscentCloud
from sparx_agency.core.planning.object_search.closing.ascent_observation import add_mask
from sparx_agency.core.planning.object_search.closing.ascent_verifier import AscentVerifier
from sparx_agency.core.planning.object_search.closing.pigeon_frame import target_detections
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
        self.clouds = {self.floor: AscentCloud()}
        self.observed_floors = set()
        self.processed = -1
        self.counts = dict.fromkeys(("takeovers", "releases", "stops", "timeouts", "unverified", "blind_frames"), 0)
        self.active = self.locked = self.terminal = False
        self.phase, self.failure, self.last_release = "SEARCH", None, None
        self.steps = 0
        self.goal_xy = self.distance = self.last_near = None
        self._previous_rgb = None

    @property
    def cloud(self):
        return self.clouds[self.floor]

    def observe(self, obs):
        if self.processed == obs.step:
            return
        consecutive = self.processed == obs.step - 1
        self.processed = obs.step
        if self.floor != self.policy.mapping.floor_id:
            self._release("floor changed")
            self.floor = self.policy.mapping.floor_id
            self.clouds.setdefault(self.floor, AscentCloud())
        if self.floor not in self.observed_floors:
            # map_controller.py:734: the first frame initializes the floor.
            self.observed_floors.add(self.floor)
            return
        origin = camera_position_world(obs.pose, obs.camera)
        rows = target_detections(self.policy, obs, self.threshold, top_first=False)
        if rows is not None:
            old = tuple(self.cloud.provisional)
            for mask, _, _ in rows:
                add_mask(self.cloud, obs, mask, self.rng)
            k = obs.camera.intrinsics
            self.cloud.prune(old, origin, obs.pose.yaw, 2 * math.atan(k.width / (2 * k.fx)), obs.camera.max_depth_m)
        else:
            self.counts["blind_frames"] += 1
        selected = self.cloud.select(origin)
        if selected is None:
            self._release("no target cloud")
            return
        # Upstream checks the cached cosine in update_object_map (policy:412),
        # before update_value_map computes this frame's cosine (policy:433).
        if self.active and rows and consecutive and self._previous_rgb is not None:
            self.verifier.observe(self._previous_rgb)
        if not self.active:
            take_over(self, obs)
            self.phase = "CLOSE"
        self.goal_xy, self.distance = selected
        self.locked = self.verifier.confirmed
        self._previous_rgb = None if self.locked else obs.rgb.copy()
        self.steps += 1
        near = self.distance < self.near_m
        stalled = near and self.last_near is not None and abs(self.distance - self.last_near) < self.progress_m
        self.terminal = self.distance <= self.stop_m or stalled
        if self.terminal and not self.locked:
            self._reject("unverified")
        elif not self.terminal and self.steps >= self.timeout_steps:
            self._reject("timeouts")
        elif near:
            self.last_near = self.distance

    def plan(self, obs, world):
        if not self.active:
            raise RuntimeError("inactive ascent closing must not own an action")
        info = {"closing_method": self.method, "range_m": self.distance, "approach_steps": self.steps}
        if self.terminal:
            self.phase = "STOP"
            self.counts["stops"] += 1
            return NavigationCommand.stop_here(dict(info, kind="target_stop", phase=self.phase))
        command = self.walk.to_target(obs, world, self.goal_xy, self.distance)
        if command is None:
            return NavigationCommand.hold(info=dict(info, kind="target_no_route"))
        return replace(command, info=dict(command.info, **info))

    def _reject(self, reason):
        self.counts[reason] += 1
        self.cloud.suppress()
        self._release(reason)

    def _release(self, reason):
        if not self.active:
            return
        self.counts["releases"] += 1
        self.last_release = reason
        self.policy._route = self.policy._goal = None
        self.policy.route_memory.clear("target_released")
        self.walk.reset()
        self.verifier.reset()
        self.active = self.locked = self.terminal = False
        self.phase, self.steps = "RELEASED", 0
        self.last_near = self.goal_xy = self.distance = None
        self._previous_rgb = None

    def interrupt_for_spawn(self, obs):
        self._release("stair spawn recovery")

    def note_action(self, action):
        """The budget counts distinct observed approach steps, not notification callbacks."""

    def note_blocked(self):
        self.walk.blocked += 1

    def diagnostics(self):
        return {"method": self.method, "phase": self.phase, "active": self.active, "locked": self.locked,
                "goal_xy": self.goal_xy, "range_m": self.distance, "approach_steps": self.steps,
                "failure": self.failure, "last_release": self.last_release, "counts": dict(self.counts),
                "disabled_cells": len(self.cloud.disabled), "marked_cells": len(self.cloud.marked),
                "provisional_groups": len(self.cloud.provisional), "verifier_calls": self.verifier.calls,
                "verifier_errors": self.verifier.errors, "match_score": self.verifier.score}
