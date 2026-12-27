import json

import numpy as np
import pytest

from sparx_agency.robots.ROBOTICAN.fleet_shim import (
    FLYING, LANDED, AxisResponse, Pinhole, climb_rate, flight_state, is_stale, move_command, pinhole_from_calib,
    snap_floor, twist_to_axes)

LINEAR = ((0, 0.0), (500, 0.2), (1000, 1.0))
YAW = ((0, 0.0), (500, 0.5), (1000, 2.0))
RESPONSE = AxisResponse(linear_mps=LINEAR, yaw_radps=YAW, yaw_axis_step_per_s=1e9)


def test_left_velocity_and_left_turn_become_negative_y_and_r():
    axes = twist_to_axes(vx=0.2, vy=0.2, wz=0.5, response=RESPONSE, previous_r=0.0, dt_s=0.1)
    assert axes == {"x": 500.0, "y": -500.0, "r": -500.0}


def test_speeds_between_samples_follow_the_curve_not_a_straight_line():
    assert twist_to_axes(0.6, 0.0, 0.0, RESPONSE, 0.0, 0.1)["x"] == 750.0


def test_axes_saturate_at_the_curves_top():
    axes = twist_to_axes(vx=-3.0, vy=-3.0, wz=-9.0, response=RESPONSE, previous_r=0.0, dt_s=0.1)
    assert axes == {"x": -1000.0, "y": 1000.0, "r": 1000.0}


def test_yaw_axis_ramps_instead_of_stepping():
    slow = AxisResponse(linear_mps=LINEAR, yaw_radps=YAW, yaw_axis_step_per_s=1000.0)
    first = twist_to_axes(0.0, 0.0, -2.0, slow, previous_r=0.0, dt_s=0.1)["r"]
    second = twist_to_axes(0.0, 0.0, -2.0, slow, previous_r=first, dt_s=0.1)["r"]
    assert (first, second) == (100.0, 200.0)


@pytest.mark.parametrize("status, z, expected", [
    (None, 1.2, LANDED),
    ('{"airborne": true}', None, LANDED),
    ('{"airborne": true}', 0.12, LANDED),
    ('{"airborne": false}', 1.2, LANDED),
    ('{"airborne": true}', 1.2, FLYING),
])
def test_flying_needs_both_the_unit_and_the_height(status, z, expected):
    assert flight_state(status, z) == expected


def test_move_command_is_the_command_units_json():
    assert json.loads(move_command({"x": 1.0, "y": 0.0, "r": 0.0})) == {"action": "move", "axes": {"x": 1.0, "y": 0.0, "r": 0.0}}


def test_a_never_seen_or_old_command_is_stale():
    assert is_stale(None, 5.0, 0.5)
    assert is_stale(4.0, 5.0, 0.5)
    assert not is_stale(4.8, 5.0, 0.5)


def test_depth_at_another_size_scales_the_calibrated_intrinsics():
    calib = {"image_width": 540, "image_height": 360, "fx": 111.8, "fy": 180.0, "cx": 269.5, "cy": 179.5}
    assert pinhole_from_calib(calib).resized(1080, 180) == Pinhole(1080, 180, 223.6, 90.0, 539.0, 89.75)


def test_points_near_the_floor_snap_onto_it_and_obstacles_stay():
    cam = Pinhole(1, 3, 100.0, 100.0, 0.0, 0.0)   # rows 0, 1, 2 at 0, 1 and 2 pixels below the axis
    depth = np.array([[5.0], [120.0], [60.0]], np.float32)   # row 1 drops 1.2 m, row 2 drops 1.2 m
    snapped = snap_floor(depth, cam, camera_height_m=1.5, margin_m=0.45)
    assert snapped[0, 0] == 5.0                                   # at or above the axis: never floor
    assert snapped[1, 0] == pytest.approx(150.0)                  # 0.3 m above the floor: snapped to it
    assert snapped[2, 0] == pytest.approx(75.0)


def test_an_obstacle_well_above_the_floor_is_kept():
    cam = Pinhole(1, 2, 100.0, 100.0, 0.0, 0.0)
    depth = np.array([[5.0], [50.0]], np.float32)   # row 1 drops 0.5 m: 1.0 m above the floor
    assert snap_floor(depth, cam, camera_height_m=1.5, margin_m=0.45)[1, 0] == 50.0


def test_the_climb_rate_closes_on_the_hold_height_and_is_capped():
    assert climb_rate(1.0, 1.3, 0.8, 0.3) == pytest.approx(0.24)
    assert climb_rate(1.6, 1.3, 0.8, 0.3) == pytest.approx(-0.24)
    assert climb_rate(0.2, 1.3, 0.8, 0.3) == 0.3   # the ranger over a rail: climb slowly, not at once
    assert climb_rate(None, 1.3, 0.8, 0.3) == 0.0
