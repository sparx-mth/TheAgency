"""The stagnation test a vision-language model judges: is the goal the agent is stuck near worth more steps?

PIGEON's ``_skip_strategy`` (``pigeon/planner/vlm_fusion_bev_planner.py``
lines 1107-1123) with ``_update_persist_xy_history``, ``_recently_stagnant``
and ``_stagnant_ban_vlm`` (lines 669-687 and 848-943). Every step:

1. **Remember where the agent stands.** A goal that differs from the last
   step's starts the history afresh.
2. **Test.** After step 40, with 40 positions held on this goal, the agent
   is stagnant when it stands within 0.6 m of their mean -- 0.1 m when the
   goal is a viewpoint. The history then starts afresh, so the test cannot
   fire again for another 40 steps.
3. **Judge.** If fewer than two stored frames see the goal, it is banned
   outright. Otherwise the model is shown the map, the colour map and up to
   four frames with the goal marked (frames that see it, drawn at random,
   filled up with the latest frames) and asked whether to ban it. A failed
   call bans nothing.

A banned goal becomes a *region* ban (``pigeon_goals.GoalBans.ban_region``):
no goal within 3.0 m of it is taken again this episode.

Upstream's history skips the two latest steps when it is read (its slice
ends at ``tstep - 1``, exclusive); that is kept. Upstream also puts a 0.5 m
obstacle disc on its map at a banned goal and excludes frontiers within the
region; this method's map and frontiers are not the closing's to change, so
the ban applies to the closing's own goals only.

numpy; OpenCV (imported on use) for the goal marker. Python 3.8 syntax.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from sparx_agency.core.planning.object_search.closing.pigeon_bev import stagnation_maps
from sparx_agency.core.planning.object_search.closing.pigeon_history import FrameHistory, StoredFrame
from sparx_agency.core.planning.object_search.closing.pigeon_settings import StagnationBanSettings

#: A goal that moved farther than this since the last step is another goal (upstream line 674).
_SAME_GOAL_M = 1e-6


class PositionHistory:
    """Where the agent stood on the goal in force (upstream's ``_persist_xy_history``)."""

    def __init__(self, settings: StagnationBanSettings) -> None:
        self.settings = settings
        self.trail: deque = deque(maxlen=settings.memory)      # (step, (x, y)), oldest first
        self.start = 0
        self._goal: Optional[np.ndarray] = None

    def note(self, step: int, xy, goal) -> None:
        """Record this step's position; ``goal`` is the goal in force, or None."""
        if goal is None:
            self._goal = None
        else:
            goal = np.asarray(goal, dtype=np.float64).reshape(2)
            if self._goal is not None and float(np.linalg.norm(goal - self._goal)) > _SAME_GOAL_M:
                self.start = int(step)
            self._goal = goal.copy()
        self.trail.append((int(step), (float(xy[0]), float(xy[1]))))
        if (int(step) + 1 - self.start) % self.settings.memory == 0:
            self.start += 1

    def held(self, step: int) -> np.ndarray:
        """``(N, 2)`` positions since the history started, without the two latest steps (as upstream reads it)."""
        rows = [xy for at, xy in self.trail if self.start <= at <= int(step) - 2]
        return np.asarray(rows, dtype=np.float64).reshape(-1, 2)

    def stagnant(self, step: int, xy, viewpoint: bool) -> bool:
        """Whether the agent has made no headway on this goal; the history starts afresh when it has not."""
        s = self.settings
        if int(step) <= s.after_step:
            return False
        held = self.held(step)
        if len(held) < s.window:
            return False
        offset = np.asarray(xy, dtype=np.float64)[:2] - held[-s.window:].mean(axis=0)
        stuck = float(np.linalg.norm(offset)) < (s.viewpoint_radius_m if viewpoint else s.radius_m)
        if stuck:
            self.start = int(step)
        return stuck


def marked(frame: StoredFrame, goal_xyz, radius_px: int) -> np.ndarray:
    """``frame``'s image with the goal marked by upstream's red disc numbered 1, where the goal falls inside it."""
    import cv2

    image = np.ascontiguousarray(frame.rgb).copy()
    pixel = frame.pixel_of(goal_xyz, radius_px, visible=False)
    if pixel is None:
        return image
    cv2.circle(image, pixel, radius_px, (0, 0, 100), 2)
    cv2.circle(image, pixel, radius_px - 1, (255, 0, 0), -1)
    width, height = cv2.getTextSize("1", cv2.FONT_HERSHEY_PLAIN, 1, 1)[0]
    cv2.putText(image, "1", (pixel[0] - width // 2, pixel[1] + height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 0, 0), 1, cv2.LINE_AA)
    return image


class StagnationJudge:
    """The test and the question for one episode.

    Args:
        settings: Its constants.
        history: The episode's frames.
        ask: ``ask(images)`` -> whether the model bans the goal (``ObjectVerifier.should_ban``).
        rng: Draws the frames shown.
    """

    def __init__(self, settings: StagnationBanSettings, history: FrameHistory, ask, rng: np.random.Generator) -> None:
        self.settings, self.history, self.ask, self.rng = settings, history, ask, rng
        self.positions = PositionHistory(settings)
        self.path: List[Tuple[float, float]] = []            # every position of the episode, for the maps
        self.counts = dict.fromkeys(("stagnant", "banned_unseen", "banned_by_model", "kept_by_model"), 0)
        self.events: List[Dict[str, Any]] = []

    def judge(self, obs, world, goal_xy, viewpoint: bool, floor_id: Any = None) -> Optional[str]:
        """Note this step; the reason the goal is to be banned, or None.

        Args:
            obs: The step's observation.
            world: The occupancy grid the maps are drawn from (None draws none and asks nothing).
            goal_xy: The closing's goal in force, or None when it holds none.
            viewpoint: The goal is a viewpoint (the tighter radius applies).
            floor_id: The storey, for the frames that may be shown.
        """
        s = self.settings
        here = (float(obs.pose.x), float(obs.pose.y))
        self.path.append(here)
        self.positions.note(obs.step, here, goal_xy)
        if not s.enabled or not self.positions.stagnant(obs.step, here, viewpoint) or goal_xy is None:
            return None
        self.counts["stagnant"] += 1
        goal = (float(goal_xy[0]), float(goal_xy[1]), float(obs.pose.z))      # on the floor the agent stands on
        frames = self.history.frames(floor_id)
        pool = [frame for frame in frames if frame.pixel_of(goal, s.marker_radius_px) is not None]
        event = {"step": int(obs.step), "goal_xy": [round(v, 2) for v in goal[:2]], "frames_seeing_goal": len(pool)}
        self.events.append(event)
        if len(pool) < s.min_goal_views:
            self.counts["banned_unseen"] += 1
            event["decision"] = "banned: fewer than %d stored frames see the goal" % s.min_goal_views
            return "stagnation near a goal that fewer than %d stored frames see" % s.min_goal_views
        if world is None:
            event["decision"] = "kept: no map to show"
            return None
        chosen = [pool[i] for i in self.rng.choice(len(pool), min(len(pool), s.max_goal_views), replace=False)]
        missing = s.max_goal_views - len(chosen)
        views = chosen + (self.history.recent(s.recent_views)[:missing] if missing > 0 else [])
        images = list(stagnation_maps(world, frames, self.path, obs.pose, goal[:2]))
        images += [marked(frame, goal, s.marker_radius_px) for frame in views]
        banned = bool(self.ask(images))
        self.counts["banned_by_model" if banned else "kept_by_model"] += 1
        event["decision"] = "banned by the model" if banned else "kept by the model"
        event["views"] = [frame.image_id for frame in views]
        return "stagnation: the model judged the goal not worth more steps" if banned else None

    def diagnostics(self) -> Dict[str, Any]:
        return {"enabled": self.settings.enabled, "counts": dict(self.counts), "events": self.events[-20:]}
