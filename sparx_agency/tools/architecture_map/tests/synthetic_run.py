"""Drives the real search policy through a small made-up home and records which block calls which.

The home is two rooms joined by a doorway, with a chair in the far one, ray-cast
into depth pictures. Mapping, frontiers, RPT*, A*, our closing and the action
converter are the real code. Only the networks are stand-ins: a detector that
sees the chair when it is in the picture, a fixed frontier score, and an ASCENT
that turns around, asks to explore, then walks to the chair and stops.
"""
from __future__ import annotations

from collections import defaultdict
import math
import sys
from typing import Dict, List, Tuple

import numpy as np

from sparx_agency.core.planning.object_search.closing.ascent_handoff import AscentStep
from sparx_agency.core.planning.object_search.closing.target_closing import TargetClosingSettings
from sparx_agency.core.planning.object_search.interfaces import Detection
from sparx_agency.core.planning.object_search.policy import RPTSearchPolicy
from sparx_agency.core.planning.object_search.settings import RPTSettings
from sparx_agency.core.planning.object_search.tests.fixtures import FakeLLM, body_actions
from sparx_agency.core.planning.objnav.agent.headless_agent import HeadlessObjNavAgent
from sparx_agency.core.planning.objnav.camera_intrinsics import intrinsics_from_hfov
from sparx_agency.core.planning.objnav.labels.datasets.mp3d import mp3d_label_mapper
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction as A
from sparx_agency.core.planning.objnav.types.camera import CameraSpec
from sparx_agency.core.planning.objnav.types.episode import ObjNavEpisode
from sparx_agency.core.planning.objnav.types.observation import ObjNavObservation
from sparx_agency.core.planning.objnav.types.pose import AgentPose
from sparx_agency.tools.architecture_map.blocks import block_files

EYE_M, CEILING_M, BODY_M = 0.88, 2.6, 0.18
CAMERA = CameraSpec(intrinsics_from_hfov(160, 120, 79.0), EYE_M, 0.5, 5.0)
#: (x0, y0, z0, x1, y1, z1), metres. The gap between the last two is the doorway.
WALLS = [(x0, y0, 0.0, x1, y1, CEILING_M) for x0, y0, x1, y1 in (
    (-2, -2.1, 9, -2), (-2, 3, 9, 3.1), (-2.1, -2, -2, 3), (9, -2, 9.1, 3),
    (3.5, -2, 3.6, -0.2), (3.5, 0.9, 3.6, 3))]
#: The versions whose target moves are ASCENT's. With perfect perception the policy is assembled the same way:
#: the simulator answers inside the ASCENT actor, which is a stand-in here.
ASCENT_CLOSES = ("version_ascent", "version_ground_truth_ascent")
CHAIR = (7.0, 1.5, 0.0, 7.5, 2.0, 0.9)


def render(pose: AgentPose, solids) -> Tuple[np.ndarray, np.ndarray]:
    """Depth along the optical axis, and which solid each pixel shows (-1: floor or ceiling)."""
    k = CAMERA.intrinsics
    u, v = np.meshgrid(np.arange(k.width) + 0.5, np.arange(k.height) + 0.5)
    right, down = (u - k.cx) / k.fx, (v - k.cy) / k.fy
    ahead = np.cos(pose.camera_pitch) - down * np.sin(pose.camera_pitch)
    rays = np.stack([ahead * np.cos(pose.yaw) + right * np.sin(pose.yaw),
                     ahead * np.sin(pose.yaw) - right * np.cos(pose.yaw),
                     -np.sin(pose.camera_pitch) - down * np.cos(pose.camera_pitch)], -1)
    eye = np.array([pose.x, pose.y, EYE_M])
    depth, shown = np.full(u.shape, np.inf), np.full(u.shape, -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        for plane in (0.0, CEILING_M):
            hit = (plane - EYE_M) / rays[..., 2]
            depth = np.where((hit > 0) & (hit < depth), hit, depth)
        for index, solid in enumerate(solids):
            a, b = (np.array(solid[:3]) - eye) / rays, (np.array(solid[3:]) - eye) / rays
            near, far = np.nanmax(np.minimum(a, b), -1), np.nanmin(np.maximum(a, b), -1)
            hit = (near > 0) & (near <= far) & (near < depth)
            depth, shown = np.where(hit, near, depth), np.where(hit, index, shown)
    depth = np.where(depth < 0.5, 0.0, np.where(depth > 5.0, np.inf, depth))
    return depth.astype(np.float32), shown


class Eyes:
    """The stand-in detector and segmenter: the chair's own pixels in the picture being decided."""

    def __init__(self):
        self.mask = None

    def detect(self, rgb):
        rows, columns = np.nonzero(self.mask)
        if len(rows) < 30:
            return []
        return [Detection("chair", 0.9, (float(columns.min()), float(rows.min()),
                                         float(columns.max() + 1), float(rows.max() + 1)))]

    def segment(self, rgb, boxes):
        return [self.mask for _ in boxes]


class StandInAscent:
    """ASCENT's side of the handoff only: look around, explore, walk to the chair once in its room, stop."""

    def __init__(self, eyes):
        self.eyes = eyes

    def reset(self, episode):
        self.known = False

    def score_frontier(self, target, sheet):
        return 0.3

    def emitted(self, action):
        pass

    def step(self, obs):
        targets, pose = self.eyes.detect(obs.rgb), obs.pose
        self.known |= bool(targets) and pose.x > 3.3
        goal = ((CHAIR[0] + CHAIR[3]) / 2, (CHAIR[1] + CHAIR[4]) / 2)
        turn = math.remainder(math.atan2(goal[1] - pose.y, goal[0] - pose.x) - pose.yaw, 2 * math.pi)
        action, mode = None, "explore"
        if obs.step < 12:
            action, mode = A.TURN_LEFT, "initialize"
        elif self.known:
            mode = "navigate"
            if math.dist((pose.x, pose.y), goal) < 1.0:
                action = A.STOP
            elif abs(turn) < math.radians(16):
                action = A.MOVE_FORWARD
            else:
                action = A.TURN_LEFT if turn > 0 else A.TURN_RIGHT
        trace = dict(step=obs.step, mode=mode, kind=mode, confirmed=action == A.STOP, target_stop=action == A.STOP,
                     delegated=action is None, detector={}, segmentation=[])
        return AscentStep(action, trace, tuple(targets), (), tuple(self.eyes.mask for _ in targets))


class Recorder:
    """A Python profiler that keeps only calls from one block of the map into another."""

    def __init__(self):
        self.block_of = {str(path): block for block, paths in block_files().items() for path in paths}
        self.stack: List = []
        self.calls: Dict[Tuple[str, str], int] = defaultdict(int)
        self.steps: List[List[str]] = []  # per step, the blocks the policy itself called, in order

    def __call__(self, frame, event, arg):
        if event == "call":
            block = self.block_of.get(frame.f_code.co_filename)
            caller = next((b for b in reversed(self.stack) if b), None)
            if block and caller and block != caller:
                self.calls[caller, block] += 1
                if caller == "policy" and block not in self.steps[-1]:
                    self.steps[-1].append(block)
            self.stack.append(block)
        elif event == "return" and self.stack:
            self.stack.pop()

    def record(self, call, *args):
        """Run ``call`` as one step of the episode."""
        self.stack = []
        self.steps.append([])
        sys.setprofile(self)
        try:
            return call(*args)
        finally:
            sys.setprofile(None)


def build_policy(version: str, eyes: Eyes) -> RPTSearchPolicy:
    """The policy as ``policy_factory.py`` assembles it for each version, around the stand-ins."""
    options = dict(map_size_m=30.0, segmentation=True)
    if version == "version_ground_truth":
        return RPTSearchPolicy(eyes, FakeLLM(), RPTSettings(**options), segmenter=eyes)
    ascent = StandInAscent(eyes)
    if version in ASCENT_CLOSES:
        options["target_closing"] = TargetClosingSettings(method="ascent")
    return RPTSearchPolicy(None, ascent, RPTSettings(**options), ascent=ascent)


def run(version: str, *, chair: bool, max_steps: int) -> Tuple[Recorder, List[A], List[str]]:
    """One episode. Returns the calls, the actions, and the closing's phase at each step."""
    eyes, recorder = Eyes(), Recorder()
    policy = build_policy(version, eyes)
    agent = HeadlessObjNavAgent(policy, mp3d_label_mapper())
    spec = body_actions(True)
    agent.reset(ObjNavEpisode("made-up/0", "made-up", "mp3d_v1", "val", "chair", CAMERA, spec, 500))
    solids = WALLS + ([CHAIR] if chair else [])
    x = y = yaw = pitch = 0.0
    actions, phases = [], []
    for step in range(max_steps):
        pose = AgentPose(x, y, 0.0, yaw, pitch)
        depth, shown = render(pose, solids)
        eyes.mask = shown == len(WALLS)
        rgb = np.full(depth.shape + (3,), 90, np.uint8)
        obs = ObjNavObservation(rgb, depth, pose, CAMERA, "chair", step)
        action = recorder.record(agent.act, obs).action
        actions.append(action)
        phases.append(policy.closing.phase)
        if action == A.STOP:
            break
        if action == A.MOVE_FORWARD:
            nx, ny = x + spec.forward_step_m * math.cos(yaw), y + spec.forward_step_m * math.sin(yaw)
            if not any(s[0] - BODY_M < nx < s[3] + BODY_M and s[1] - BODY_M < ny < s[4] + BODY_M for s in solids):
                x, y = nx, ny
        yaw += spec.turn_angle_rad * ((action == A.TURN_LEFT) - (action == A.TURN_RIGHT))
        pitch += spec.tilt_angle_rad * ((action == A.LOOK_DOWN) - (action == A.LOOK_UP))
        yaw = math.remainder(yaw, 2 * math.pi)
    return recorder, actions, phases
