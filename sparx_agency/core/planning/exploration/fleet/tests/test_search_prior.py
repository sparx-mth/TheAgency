import numpy as np
import pytest

from sparx_agency.core.planning.exploration.fleet import FREE, OCCUPIED, UNKNOWN
from sparx_agency.core.planning.exploration.fleet.detections import DetectionBoard
from sparx_agency.core.planning.exploration.fleet.messages import Detection
from sparx_agency.core.planning.exploration.fleet.search_prior import (
    PriorSettings, attractors, landmark_label, prior_scale)
from sparx_agency.core.planning.exploration.fleet.tests.test_falcon_step import CAMERA, stepper, world_of
from sparx_agency.core.planning.objnav.types.pose import AgentPose


def corridor_open_both_ends():
    """12 m of corridor, unknown past both ends; a drone at x = 4 m is nearer the west end."""
    grid = np.full((40, 160), UNKNOWN, np.int8)
    grid[12:28, 10:130] = OCCUPIED
    grid[14:26, 10:130] = FREE
    return world_of(grid)


def test_no_sighted_landmark_means_no_scale():
    assert prior_scale(corridor_open_both_ends(), [], PriorSettings(("Van",))) is None


def test_the_discount_covers_the_radius_around_each_landmark():
    world = corridor_open_both_ends()
    scale = prior_scale(world, [(13.0, 2.0)], PriorSettings(("Van",), discount=0.3, radius_m=2.0))
    assert scale[20, 130] == pytest.approx(0.3)
    assert scale[20, 40] == 1.0


def test_only_landmarks_of_the_target_types_attract():
    board = DetectionBoard()
    board.add(Detection("R1", 0.0, landmark_label("Van"), 13.0, 2.0, 1.0, 1.0))
    board.add(Detection("R2", 0.0, landmark_label("Iskander"), 1.0, 2.0, 1.0, 1.0))
    board.add(Detection("R2", 0.0, "civilian", 5.0, 2.0, 1.0, 1.0))
    assert attractors(board, PriorSettings(("Van", "Truck"))) == [(13.0, 2.0)]


def test_a_discounted_far_frontier_wins_the_relocation():
    world = corridor_open_both_ends()
    pose = AgentPose(4.0, 2.0, 0, 0)
    nearest = stepper().plan(world, pose, CAMERA, 1.6, [], [], 0, prefer_global=True)
    scale = prior_scale(world, [(13.0, 2.0)], PriorSettings(("Van",), discount=0.2, radius_m=2.0))
    steered = stepper().plan(world, pose, CAMERA, 1.6, [], [], 0, prefer_global=True, prior_scale=scale)
    assert nearest.status == steered.status == "relocating"
    assert nearest.target.xy[0] < 4.0 < 11.0 < steered.target.xy[0]


def test_prior_settings_reject_a_discount_outside_zero_to_one():
    with pytest.raises(ValueError):
        PriorSettings(("Van",), discount=0.0)
    with pytest.raises(ValueError):
        PriorSettings(("Van",), discount=1.5)
    assert not PriorSettings().active
