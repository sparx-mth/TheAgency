"""Adapt ASCENT's action ownership to ObjectNav. No target decisions are made here."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from sparx_agency.core.planning.object_search.closing.pigeon_handover import take_over
from sparx_agency.core.planning.object_search.interfaces import Detection
from sparx_agency.core.planning.object_search.perception.cycle import DetectionCycle
from sparx_agency.core.planning.objnav.action_converter.transition import apply_action
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction, LOOK_ACTIONS
from sparx_agency.core.planning.objnav.types.command import NavigationCommand


@dataclass(frozen=True)
class AscentStep:
    """An action of None delegates this decision to the existing RPT search."""

    action: Optional[DiscreteAction]
    trace: dict
    targets: Tuple[Detection, ...] = ()
    stairs: Tuple[Detection, ...] = ()
    masks: Tuple[np.ndarray, ...] = ()


class AscentPerception(DetectionCycle):
    """A single native update supplies the decision, display and optional legacy ablation."""

    def __init__(self, policy):
        super().__init__(policy)
        self.pipeline = policy.ascent
        self.pipeline.reset(policy.episode)
        self.result = None

    def observe(self, obs):
        if self.step == obs.step:
            return
        # Never use generic detector back-off, deduplication, mask batching or box-depth fallback.
        result = self.pipeline.step(obs)
        if len(result.targets) != len(result.masks) or result.trace['step'] != obs.step:
            raise RuntimeError('Incomplete or out-of-order ASCENT update')
        self.result, self.step = result, obs.step
        self.raw = result.targets + result.stairs
        targets = result.targets
        if not self.policy.native_closing:
            # Only the legacy consumer needs the repository label for e.g. 'framed photograph'.
            target = self.policy.target
            targets = tuple(d if target.accepts(d.cls) else Detection(target.detector_prompts[0], d.conf, d.xyxy)
                            for d in targets)
        self.detections = targets + result.stairs
        self.masks = dict(zip(targets, result.masks))
        self.projections = []
        self.counts['raw_frames'] += 1
        self.counts['segmented_boxes'] += len(result.masks)
        self.detector_evidence = result.trace['detector']
        self.segmenter_evidence = result.trace['segmentation']
        if self.policy.building:
            self.policy.building.semantic_stair_hint = bool(result.stairs)


def action_command(action, pose, spec, info):
    """Use the existing exact-plan rung, not pathfinding or heading quantization."""
    if action == DiscreteAction.STOP:
        return NavigationCommand.stop_here(info)
    after = apply_action(pose, action, spec)
    if action in LOOK_ACTIONS:
        return NavigationCommand.hold(camera_pitch=after.camera_pitch, info=info)
    return NavigationCommand.follow([(after.x, after.y)], actions=(action,),
                                    plan_pose=(pose.x, pose.y, pose.yaw), info=info)


class AscentClosing:
    """Keep RPT's observation updates alive, pause its route only on native takeover."""

    method = 'ascent'

    def __init__(self, policy, *, target_only=False):
        if not target_only or not isinstance(policy.perception, AscentPerception):
            raise ValueError('ASCENT closing requires native MP3D perception')
        self.policy, self.target_only = policy, target_only
        self.active = self.locked = False
        self.action = self.failure = self.last_release = None
        self.phase = 'SEARCH'
        self.counts, self.trace = Counter(), {}

    def observe(self, obs):
        result = self.policy.perception.result
        self.action, self.trace = result.action, result.trace
        self.locked = self.trace['confirmed']
        mode = self.trace['mode']
        self.counts[mode] += 1
        if self.trace.get('rejection'):
            self.last_release = self.trace['rejection']
            self.counts[self.last_release] += 1
        if self.trace.get('target_stop'):
            self.counts['stops'] += 1
        # Initialization, alignment and history overrides are not target approaches.
        # A search-only camera or stair proposal has already been delegated to RPT.
        if self.action is None or mode != 'navigate' or self.trace.get('delegated'):
            if self.active:
                self.counts['releases'] += 1
                self.policy.route_memory.clear('target_released')
                self.policy._route = self.policy._goal = None
            self.active = False
            self.phase = 'SEARCH' if self.action is None else mode.upper()
            return
        if not self.active:
            take_over(self, obs)
        self.phase = 'STOP' if self.trace.get('target_stop') else mode.upper()

    def plan(self, obs, world):
        if self.action is None:
            raise RuntimeError('ASCENT yielded this action to exploration')
        if not self.active:
            self.policy._action_owner = 'warmup' if self.phase == 'INITIALIZE' else 'ascent'
        info = dict(kind=self.trace['kind'], closing_method=self.method, range_m=self.trace.get('range_m'),
                    approach_steps=self.trace.get('approach_steps'), gate=self.trace.get('stop'))
        return action_command(self.action, obs.pose, self.policy.episode.action_spec, info)

    def note_action(self, action):
        if self.action != action:
            raise RuntimeError('Native action changed before execution')

    def note_blocked(self):
        # Telemetry only. A refused step is not a separate ASCENT rejection condition.
        self.counts['blocked_forward'] += 1

    def diagnostics(self):
        return dict(method=self.method, active=self.active, phase=self.phase, locked=self.locked,
                    failure=self.failure, last_release=self.last_release, counts=dict(self.counts),
                    trace=self.trace, floor_id=self.trace.get('floor'), range_m=self.trace.get('range_m'),
                    visible=bool(self.trace.get('detector', {}).get('targets')), confirmed=self.locked,
                    verification=self.trace.get('verification'), blip_itc=self.trace.get('blip_itc'))
