"""The stagnation test a vision-language model judges, its region ban, and the geometry of the final check.

Unit tests of ``pigeon_stagnation``, ``pigeon_goals.GoalBans`` and
``pigeon_final_check``'s frame geometry, then the stagnation rule through
the real closing: an agent that stands still while it holds a goal.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from sparx_agency.core.planning.object_search.closing.pigeon_final_check import (
    CheckView, depth_matched_view, projected_pixels, select_views)
from sparx_agency.core.planning.object_search.closing.pigeon_goals import GoalBans
from sparx_agency.core.planning.object_search.closing.pigeon_history import FrameHistory
from sparx_agency.core.planning.object_search.closing.pigeon_settings import FinalCheckSettings, StagnationBanSettings
from sparx_agency.core.planning.object_search.closing.pigeon_stagnation import PositionHistory, StagnationJudge
from sparx_agency.core.planning.object_search.tests.fixtures import episode, frame
from sparx_agency.core.planning.object_search.tests.pigeon_fixtures import Verdict, at, pigeon_policy

GOAL = (2.0, 0.0)


def standing_still(steps, goal=GOAL):
    history = PositionHistory(StagnationBanSettings())
    for step in range(steps):
        history.note(step, (0.0, 0.0), goal)
    return history


def test_stagnation_needs_forty_positions_on_one_goal_after_step_forty():
    history = standing_still(41)
    assert len(history.held(40)) == 39, "upstream's slice leaves the two latest steps out"
    assert not history.stagnant(40, (0.0, 0.0), False), "not before step 41"
    history.note(41, (0.0, 0.0), GOAL)
    assert history.stagnant(41, (0.0, 0.0), False) and history.start == 41, "the history starts afresh"
    history.note(42, (0.0, 0.0), GOAL)
    assert not history.stagnant(42, (0.0, 0.0), False)
    moved = standing_still(60)
    moved.note(60, (0.0, 0.0), (5.0, 0.0))
    assert moved.start == 60 and not moved.stagnant(60, (0.0, 0.0), False), "another goal is another history"
    walking = PositionHistory(StagnationBanSettings())
    for step in range(60):
        walking.note(step, (0.25 * step, 0.0), GOAL)
    assert not walking.stagnant(59, (0.25 * 59, 0.0), False)
    assert standing_still(50).stagnant(49, (0.3, 0.0), False), "0.3 m from the mean is within 0.6 m"
    assert not standing_still(50).stagnant(49, (0.3, 0.0), True), "a viewpoint goal allows 0.1 m"


def test_a_region_ban_refuses_goals_within_three_metres_and_a_point_ban_within_half_a_metre():
    bans = GoalBans(0.5, 3.0)
    assert bans.ban((1.0, 0.0), "no route", 3) and bans.is_banned((1.4, 0.0)) and not bans.is_banned((1.6, 0.0))
    assert bans.ban_region((10.0, 0.0), "stagnation", 50)
    assert bans.is_banned((12.9, 0.0)) and not bans.is_banned((13.1, 0.0))
    assert not bans.ban_region((11.0, 0.0), "again", 60), "already inside a banned region"
    assert not bans.ban((10.5, 0.0), "no route", 61), "a point inside a region is banned already"
    assert [(row.get("region", False), row["radius_m"]) for row in bans.diagnostics()] == [(False, 0.5), (True, 3.0)]


def test_a_goal_no_stored_frame_sees_is_banned_without_asking_the_model():
    ep, asked = episode(), []
    history = FrameHistory()
    judge = StagnationJudge(StagnationBanSettings(), history, lambda images: asked.append(images) or True,
                            np.random.default_rng(0))
    reasons = []
    for step in range(43):
        obs = frame(ep, step, depth=2.0)
        history.add(obs)
        reasons.append(judge.judge(obs, None, (-3.0, 0.0), False))        # the goal lies behind the camera
    assert reasons[:41] == [None] * 41 and "fewer than 2 stored frames see" in reasons[41] and reasons[42] is None
    assert asked == [] and judge.counts["banned_unseen"] == 1 and len(history) == 43
    idle = StagnationJudge(StagnationBanSettings(), history, lambda images: True, np.random.default_rng(0))
    assert all(idle.judge(frame(ep, step, depth=2.0), None, None, False) is None for step in range(60)), \
        "without a goal of the closing's there is nothing to ban"


def wall_patch(x=2.0):
    """A 0.4 m square of points on a wall ``x`` metres ahead, at the camera's height."""
    return np.array([[x, y, z] for y in np.arange(-0.2, 0.21, 0.05) for z in np.arange(0.68, 1.09, 0.05)])


def test_a_frame_is_kept_only_where_its_depth_agrees_with_the_cloud():
    ep, history, s = episode(), FrameHistory(), FinalCheckSettings()
    points, centre = wall_patch(), np.array([2.0, 0.0, 0.88])
    seen = history.add(frame(ep, 0, depth=2.0))
    projection = projected_pixels(seen, points, s)
    assert projection is not None and len(projection[0]) == 81
    view = depth_matched_view(seen, projection, [((250.0, 170.0, 390.0, 310.0), 0.5)], centre, s)
    assert view is not None and view.ratio == 1.0 and view.score == 0.5 and len(view.pixels) == 81
    assert depth_matched_view(seen, projection, [((0.0, 0.0, 50.0, 50.0), 0.9)], centre, s) is None, "no box holds it"
    assert depth_matched_view(seen, projection, [], centre, s) is None
    hidden = history.add(frame(ep, 1, depth=1.0))                     # something stands a metre nearer
    assert depth_matched_view(hidden, projected_pixels(hidden, points, s), [((250.0, 170.0, 390.0, 310.0), 0.5)],
                              centre, s) is None, "the depth there is not the object's"
    assert projected_pixels(seen, points[:5], s) is None, "fewer than twelve points in view"
    assert projected_pixels(seen, wall_patch(x=-2.0), s) is None, "behind the camera"


def test_views_are_chosen_best_first_and_then_spread_in_bearing():
    def view(image_id, ratio, score, bearing):
        return CheckView(SimpleNamespace(image_id=image_id), np.zeros((0, 2)), ratio, 10, score, 2.0, bearing)

    candidates = [view(1, 0.90, 0.3, 0.0), view(2, 0.95, 0.2, 0.1), view(3, 0.50, 0.9, 3.0),
                  view(4, 0.60, 0.5, 1.5), view(5, 0.40, 0.1, -1.5), view(6, 0.99, 0.1, 0.05)]
    assert [v.frame.image_id for v in select_views(candidates, 4)] == [6, 3, 5, 4]
    assert [v.frame.image_id for v in select_views(candidates, 1)] == [6] and select_views([], 4) == []


def watch(policy, ep, steps):
    """Show frames to perception and the closing alone: an agent that stands still, as a stuck one does."""
    for step in steps:
        obs = at(ep, step)
        policy.perception.observe(obs)
        policy.closing.observe(obs)


def test_the_model_bans_a_goal_the_agent_stagnates_near_and_the_region_is_not_taken_again():
    llm = Verdict("True", ban="1")
    policy, ep = pigeon_policy(llm)
    policy.plan(at(ep, 0))
    closing = policy.closing
    watch(policy, ep, range(1, 41))
    assert closing.active and llm.ban_questions == [], "forty steps on one goal: not yet"
    watch(policy, ep, [41])
    user, sent = llm.ban_questions[0]
    assert "The semantic search target is chair." in user and "Reply 1 if this goal region should be banned" in user
    assert len(sent["images_jpeg"]) == 6, "the map, the colour map and four views with the goal marked"
    assert len(closing.bans.regions) == 1 and closing.counts["regions_banned"] == 1
    assert not closing.active and "stagnation" in closing.last_release
    assert len(closing.memory.objects) == 1 and closing.memory.reliable, "the object stays in the memory"
    command = policy.plan(at(ep, 42))
    assert not closing.active and not command.stop, "its points lie in the banned region: the search has the action"
    kept = Verdict("True", ban="0")
    policy, ep = pigeon_policy(kept)
    policy.plan(at(ep, 0))
    watch(policy, ep, range(1, 45))
    assert len(kept.ban_questions) == 1 and policy.closing.active and policy.closing.bans.regions == []
    assert policy.closing.judge.counts["kept_by_model"] == 1
