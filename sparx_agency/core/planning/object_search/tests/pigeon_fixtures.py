"""Shared doubles for the PIGEON closing's tests: a synthetic scene, a segmenter, a detector and a model.

The scene is a wall 2 m ahead of the origin with one box of the target on
it (:func:`at`). The segmenter returns each box as its own mask, the
detector can re-detect its class on a stored frame the way the ``pigeon``
detection service does, and the model answers each of PIGEON's prompts as
told and keeps what it was asked.
"""
from __future__ import annotations

import numpy as np

from sparx_agency.core.planning.object_search.interfaces import Detection
from sparx_agency.core.planning.object_search.policy import RPTSearchPolicy
from sparx_agency.core.planning.object_search.settings import RPTSettings
from sparx_agency.core.planning.object_search.tests.fixtures import (
    FakeDetector, FakeLLM, benchmark_camera, body_actions, frame)
from sparx_agency.core.planning.objnav.labels.datasets.mp3d import mp3d_label_mapper
from sparx_agency.core.planning.objnav.types.episode import ObjNavEpisode
from sparx_agency.core.planning.objnav.types.pose import AgentPose

#: Range of the wall from the origin, metres.
WALL_M = 2.03


class BoxSegmenter:
    """The mask of a box is the box."""

    def segment(self, rgb, boxes):
        masks = []
        for x1, y1, x2, y2 in boxes:
            mask = np.zeros(rgb.shape[:2], dtype=bool)
            mask[int(y1):int(y2), int(x1):int(x2)] = True
            masks.append(mask)
        return masks


class Verdict(FakeLLM):
    """A frontier scorer that also answers PIGEON's prompts.

    Args:
        answer: The reply to the confirmation prompt.
        fail: An exception the confirmation call raises instead.
        final: The reply to the final check before a STOP.
        ban: The reply to the stagnation question.
    """

    def __init__(self, answer="True", fail=None, final="True", ban="0"):
        super().__init__()
        self.answer, self.fail, self.final, self.ban = answer, fail, final, ban
        self.confirmations, self.candidates, self.final_checks, self.ban_questions = [], 0, [], []

    def chat_json(self, system, user, **kwargs):
        if "image recognition assistant" in user:
            self.confirmations.append((user, kwargs))
            if self.fail is not None:
                raise self.fail
            return {"thought": "looked at it", "answer": self.answer}
        if "green outlines" in user:
            self.final_checks.append((user, kwargs))
            return {"thought": "looked at the outline", "answer": self.final}
        if "temporarily ban" in user:
            self.ban_questions.append((user, kwargs))
            return {"thought": "looked at the maps", "answer": self.ban}
        if "helps the object detector" in system:
            self.candidates += 1
            return {"thought": "similar seats", "answer": ["bench", "couch", "stool", 0.5]}
        return super().chat_json(system, user, **kwargs)


class RecheckDetector(FakeDetector):
    """A detector that can also re-detect its class on a stored frame, as the ``pigeon`` service does."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rechecks = []

    def recheck(self, rgb, cls, threshold):
        self.rechecks.append((cls, threshold))
        return [Detection(cls, 0.4, (270.0, 190.0, 370.0, 290.0))]


class ScopedDetector(RecheckDetector):
    """A detector that takes per-episode prompts, as the detection service does."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prompts = []

    def set_episode_prompts(self, prompts):
        self.prompts.append(tuple(prompts))


def pigeon_policy(llm=None, detector=None, category="chair", max_steps=500, **closing):
    """A reset, warmed-up policy on the ``pigeon`` closing; ``closing`` holds further ``target_closing`` fields."""
    settings = RPTSettings(map_size_m=20.0, segmentation=True, doorway_peek={"enabled": False},
                           target_closing=dict({"method": "pigeon"}, **closing))
    policy = RPTSearchPolicy(detector or RecheckDetector(category), llm or Verdict(), settings, segmenter=BoxSegmenter())
    ep = ObjNavEpisode("synthetic/0", "synthetic", "mp3d", "val", category, benchmark_camera(), body_actions(),
                       max_steps, metadata={})
    policy.reset(ep, mp3d_label_mapper().target_labels(category))
    policy.warmup_actions = policy.settings.warmup_steps
    policy._warmup_pending = False
    return policy, ep


def at(ep, step, x=0.0, yaw=0.0):
    """The frame of an agent ``x`` metres toward the wall."""
    return frame(ep, step, depth=WALL_M - x, pose=AgentPose(x, 0, 0, yaw))
