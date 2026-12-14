import math

import pytest

from sparx_agency.core.planning.exploration.fleet.own_map import BodyPose
from sparx_agency.tasks.planning.falcon_fleet.pose_history import PoseHistory


def history_at_30hz(seconds=2.0):
    history = PoseHistory(horizon_s=3.0, max_gap_s=0.1)
    for i in range(int(seconds * 30) + 1):
        t = i / 30.0
        history.add(t, BodyPose(t, 0.0, 1.4, 0.0))   # 1 m/s along +x
    return history


def test_a_late_image_gets_the_pose_from_when_it_was_taken():
    history = history_at_30hz()
    pose = history.at(1.0 + 1 / 60.0)            # 0.98 s older than the newest sample
    assert pose.x == pytest.approx(1.0 + 1 / 60.0)


def test_outside_the_history_there_is_no_pose():
    history = history_at_30hz()
    assert history.at(-0.5) is None
    assert history.at(2.5) is None


def test_a_hole_in_the_odometry_is_not_bridged():
    history = PoseHistory(max_gap_s=0.1)
    history.add(0.0, BodyPose(0, 0, 1, 0))
    history.add(0.5, BodyPose(1, 0, 1, 0))
    assert history.at(0.25) is None
    assert history.at(0.5).x == 1


def test_yaw_interpolates_the_short_way_across_pi():
    history = PoseHistory()
    history.add(0.0, BodyPose(0, 0, 1, math.pi - 0.1))
    history.add(0.05, BodyPose(0, 0, 1, -math.pi + 0.1))
    assert abs(history.at(0.025).yaw) == pytest.approx(math.pi)


def test_old_samples_fall_out_and_a_clock_restart_clears():
    history = history_at_30hz(seconds=5.0)
    assert history.at(1.0) is None and history.at(4.5) is not None
    history.add(0.0, BodyPose(9, 9, 1, 0))       # /clock went back to zero
    assert history.at(4.5) is None and history.at(0.0).x == 9
