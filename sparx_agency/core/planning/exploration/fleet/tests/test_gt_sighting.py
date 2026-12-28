import math

import pytest

from sparx_agency.core.planning.exploration.fleet.gt_sighting import GtSighting, SearchTarget

TARGET = SearchTarget("toilet", 5.0, 0.0, 0.4)


def sighting(clear=True):
    return GtSighting(TARGET, math.radians(135), 0.5, 6.0, lambda camera, target: clear)


@pytest.mark.parametrize("camera, yaw, seen", [
    ((0.0, 0.0, 1.4), 0.0, True),                     # straight ahead
    ((0.0, 0.0, 1.4), math.radians(60), True),        # inside the 67.5 deg half field
    ((0.0, 0.0, 1.4), math.radians(80), False),       # just outside it
    ((0.0, 0.0, 1.4), math.pi, False),                # behind
    ((-2.0, 0.0, 1.4), 0.0, False),                   # 7 m: past range
    ((4.8, 0.0, 1.4), 0.0, False),                    # under min range: below the camera's view
])
def test_the_target_is_seen_only_in_the_camera_wedge(camera, yaw, seen):
    assert sighting().sees(camera, yaw) is seen


def test_a_wall_in_between_hides_the_target():
    assert not sighting(clear=False).sees((0.0, 0.0, 1.4), 0.0)


def test_the_line_is_only_traced_when_the_target_is_in_view():
    traced = []
    s = GtSighting(TARGET, math.radians(135), 0.5, 6.0, lambda a, b: traced.append(a) or True)
    s.sees((0.0, 0.0, 1.4), math.pi)
    assert traced == []


def test_a_target_needs_a_label_and_a_finite_position():
    with pytest.raises(ValueError):
        SearchTarget("", 0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        SearchTarget("toilet", math.nan, 0.0, 0.0)
