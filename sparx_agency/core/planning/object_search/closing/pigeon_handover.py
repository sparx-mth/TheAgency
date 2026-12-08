"""Taking the action from the search and handing it back: the PIGEON closing's seam with the policy.

Everything the closing does to the policy it runs under is here, so that
what it touches can be read in one place:

* :func:`requirements` -- what the preset needs of the policy's services,
  refused loudly when missing (no silent fall back).
* :func:`scope_detector` -- the detector is asked for PIGEON's one class,
  and for stairs as before: upstream's query list is ``[target,
  staircases]``, and the stair detections belong to this method's own stair
  handling, which the closing must not starve.
* :func:`search_needs_goal` -- upstream offers a suspect's viewpoint only
  when its planner next chooses a goal (none in force, or within a metre of
  it; never during the opening look-around). The search's goal is read
  here, never written.
* :func:`take_over` / :func:`release` -- the route in force is dropped at
  the take-over and nothing else of the search is changed; at the release
  the frontier search and RPT* resume on the next action exactly as after
  any other interruption (a glance, a stair recovery).

Python 3.8 syntax.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

from sparx_agency.core.common.types import normalize_angle
from sparx_agency.core.planning.object_search.closing.pigeon_settings import (
    PIGEON, PigeonClosingSettings, paper_class_name)
from sparx_agency.core.planning.object_search.interfaces import ground_truth_semantics
from sparx_agency.core.planning.object_search.perception.target_prompts import STAIR_LABELS
from sparx_agency.core.planning.objnav.types.command import NavigationCommand


#: What the closing counts over an episode (``diagnostics()["counts"]``).
COUNTERS = ("takeovers", "releases", "locks", "stops", "blind_frames", "blocked_steps", "goals_banned",
            "regions_banned", "views_given_up", "stops_vetoed", "last_resorts", "last_step_stops")


def class_name(policy, settings: PigeonClosingSettings) -> str:
    """The class the detector is asked for: PIGEON's name for the target, or the policy's first prompt.

    Raises:
        ValueError: The dataset's label table does not accept that name for the target.
    """
    target = policy.target
    name = paper_class_name(target.category) if settings.paper_class_names else target.detector_prompts[0]
    if not target.accepts(name):
        raise ValueError("the target %r does not accept PIGEON's class name %r; add it to the dataset's label "
                         "table" % (target.category, name))
    return name


def requirements(policy, settings: PigeonClosingSettings) -> Tuple[Any, Optional[Callable]]:
    """``(vision-language client, detector recheck)`` of a policy that can run the preset.

    Raises:
        ValueError: The policy has no vision-language model, no segmenter,
            segments boxes the closing would not fuse, or -- with the final
            check on -- a detector that cannot re-detect on a stored frame.
    """
    client = getattr(policy, "vlm_client", None)
    if client is None:
        raise ValueError("the pigeon closing verifies objects with a vision-language model and this policy has "
                         "none; run it with --agent rpt")
    if not policy.settings.segmentation:
        raise ValueError("the pigeon closing fuses the points of segmentation masks; turn `segmentation` on "
                         "(no silent fall back to boxes)")
    floor = min(policy.settings.detection_confidence, policy.settings.target_closing.track_confidence)
    if settings.score_threshold < floor:
        raise ValueError("pigeon score_threshold lies under the confidence the target's boxes are segmented at")
    recheck = getattr(policy.detector, "recheck", None)
    if settings.final_check.enabled and (recheck is None or getattr(policy.detector, "recheck_available", True) is False):
        raise ValueError("the pigeon closing's final check re-detects the target on stored frames and this detector "
                         "offers no `recheck`; serve the detector with --backend pigeon, or set "
                         "target_closing.pigeon.final_check.enabled to false (no silent skip)")
    return client, recheck


def scope_detector(policy, settings: PigeonClosingSettings, class_name: str) -> Optional[List[str]]:
    """Ask the detector for PIGEON's class (and stairs, while the method handles stairs); returns what is asked.

    None when the policy's own prompts stand: the setting is off, the
    detector takes no episode prompts, or it reads annotations.
    """
    configure = getattr(policy.detector, "set_episode_prompts", None)
    if not settings.paper_class_names or configure is None or ground_truth_semantics(policy.detector):
        return None
    prompts = [class_name]
    if getattr(policy, "building", None) is not None:
        prompts += [label for label in sorted(STAIR_LABELS) if label != class_name]
    configure(tuple(prompts))
    return prompts


def search_needs_goal(policy, agent_xy, range_m: float) -> bool:
    """Whether the search would choose a goal now: its look-around is over and it holds no goal, or stands near it."""
    if getattr(policy, "warmup_actions", 0) < getattr(policy, "warmup_turns", 0):
        return False
    goal = getattr(policy, "_goal", None)
    return goal is None or math.dist((float(agent_xy[0]), float(agent_xy[1])),
                                     (float(goal[0]), float(goal[1]))) <= float(range_m)


def take_over(closing, obs) -> None:
    """The closing takes the action: the search's route is dropped, its looks to the side are ended."""
    p = closing.policy
    closing.active = True
    closing.counts["takeovers"] += 1
    p.route_memory.clear("target_takeover")
    p._route = p._goal = None
    if not closing.target_only:
        p.peek.cancel(obs, "target_takeover", restore=False)
    p.camera_control.inspection = None
    glances = getattr(p, "glances", None)
    if glances is not None and glances.active is not None:
        glances.abort(obs, "target_takeover")


def release(closing, obs, why: str) -> None:
    """The closing hands the action back; the search resumes on the next action with nothing of its own changed."""
    p = closing.policy
    closing.counts["releases"] += 1
    closing.last_release = why
    if not closing.target_only:
        p._target_xy = p._target_id = p._target_floor_id = None
    p._route = p._goal = None
    p.route_memory.clear("target_released")
    closing.walk.reset()
    closing.progress.reset()
    closing.active = closing.locked = closing.last_resort = False
    closing.mode = closing.goal_xy = closing.view = None
    closing.phase = "RELEASED"


def release_turn(closing, obs) -> NavigationCommand:
    """The one turn in place the action is handed back with (upstream's ``turn_left`` on leaving a goal)."""
    turn = closing.policy.episode.action_spec.turn_angle_rad
    return NavigationCommand.hold(final_yaw=normalize_angle(obs.pose.yaw + turn),
                                  info={"kind": "target_released", "phase": "RELEASED",
                                        "reason": "%s; the search resumes" % closing.last_release})


def target_stop(closing, info: Dict[str, Any], distance: float) -> NavigationCommand:
    """The STOP at the target: its nearest point is within the stop distance in plan view."""
    closing.counts["stops"] += 1
    closing.phase = "STOP"
    return NavigationCommand.stop_here(dict(
        info, kind="target_stop", phase="STOP",
        reason="the target's nearest point is %.2f m away, within the stop distance of %.2f m"
               % (distance, closing.settings.stop_distance_m)))


def last_step_stop(closing) -> NavigationCommand:
    """The STOP of the episode's last allowed action (``planner/vlm_fusion_bev_planner.py`` lines 340-365)."""
    closing.counts["last_step_stops"] += 1
    return NavigationCommand.stop_here({"kind": "last_step_stop", "phase": "STOP", "closing_method": PIGEON,
                                        "reason": "the episode's last allowed action is a STOP"})


def diagnostics(closing) -> Dict[str, Any]:
    """The closing's record of the episode (``episode_info()["target_closing"]``)."""
    seen = closing.sighting()
    obj = None if closing.view is None else closing.view[0]
    pursued = closing.memory.object(closing.pursued)
    centre = None if pursued is None else pursued.center
    return {"method": PIGEON, "active": closing.active, "locked": closing.locked, "persistent_lock": closing.locked,
            "phase": closing.phase, "mode": closing.mode, "failure": closing.failure,
            "started_step": closing.started, "last_seen_step": seen.get("step", -1),
            "visible": seen.get("step") == closing.processed, "bbox": seen.get("bbox"),
            "confidence": seen.get("confidence"), "label": closing.class_name,
            "xyz": None if centre is None else [float(v) for v in centre],
            "floor_id": closing.policy.mapping.floor_id,
            "goal_xy": None if closing.goal_xy is None else [round(v, 3) for v in closing.goal_xy],
            "viewpoint": None if obj is None else {"object_id": int(obj.id),
                                                   "xy": [round(float(v), 3) for v in closing.view[1]]},
            "consecutive_frames": 0, "releases": closing.counts["releases"], "last_release": closing.last_release,
            "counts": dict(closing.counts), "direct_steps": closing.walk.direct_steps,
            "detector_prompts": closing.detector_prompts, "banned": closing.bans.diagnostics(),
            "frames_kept": len(closing.history), "frames_kept_mb": round(closing.history.megabytes(), 1),
            "memory": closing.memory.diagnostics(), "verifier": closing.verifier.diagnostics(),
            "final_check": closing.check.diagnostics(), "stagnation_ban": closing.judge.diagnostics()}
