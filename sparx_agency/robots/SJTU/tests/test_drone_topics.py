import pytest

from sparx_agency.robots.SJTU.adapters import topics
from sparx_agency.robots.SJTU.adapters.drone_topics import DroneTopics


def test_default_namespace_matches_the_single_drone_constants():
    names = DroneTopics.for_namespace(topics.NAMESPACE)
    assert names.cmd_vel == topics.CMD_VEL
    assert names.takeoff == topics.TAKEOFF
    assert names.land == topics.LAND
    assert names.posctrl == topics.POSCTRL
    assert names.odom == topics.ODOM
    assert names.state == topics.STATE
    assert names.bumper_states == topics.BUMPER_STATES
    assert names.front_image == topics.FRONT_IMAGE
    assert names.front_camera_info == topics.FRONT_CAMERA_INFO
    assert names.front_depth_image == topics.FRONT_DEPTH_IMAGE
    assert names.front_depth_camera_info == topics.FRONT_DEPTH_CAMERA_INFO
    assert names.frame_odom == topics.FRAME_ODOM
    assert names.frame_base_link == topics.FRAME_BASE_LINK


def test_a_second_drone_shares_no_name_with_the_first():
    first, second = DroneTopics.for_namespace("/d1"), DroneTopics.for_namespace("/d2")
    assert second.cmd_vel == "/d2/cmd_vel"
    assert second.frame_odom == "d2/odom"
    shared = set(vars(first).values()) & set(vars(second).values())
    assert shared == set()


@pytest.mark.parametrize("bad", ["d1", "/", "/d1/", ""])
def test_malformed_namespace_is_refused(bad):
    with pytest.raises(ValueError):
        DroneTopics.for_namespace(bad)
