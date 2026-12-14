"""fleet_spawn.py lives in the sim overlay (copied into sjtu_project), so it is loaded by path."""
import importlib.util
import math
import os
from pathlib import Path

import pytest
import yaml

OVERLAY = Path(__file__).resolve().parents[1] / "sim_overlay" / "sjtu_drone_bringup" / "sjtu_drone_bringup"
_spec = importlib.util.spec_from_file_location("fleet_spawn", OVERLAY / "fleet_spawn.py")
fleet_spawn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fleet_spawn)


def test_two_drones_with_and_without_yaw():
    fleet = fleet_spawn.parse_fleet("d1:1,1,2; d2:4,1,2,3.14")
    assert fleet[0] == fleet_spawn.DroneSpec("/d1", 1.0, 1.0, 2.0, 0.0)
    assert fleet[1].namespace == "/d2" and fleet[1].yaw == pytest.approx(3.14)


@pytest.mark.parametrize("bad", [
    "", ";", "d1", "d1:1,1", "d1:1,1,2,3,4", "1d:1,1,2", "d-1:1,1,2", "d1:a,1,2", "d1:nan,1,2",
])
def test_malformed_specs_raise(bad):
    with pytest.raises(ValueError):
        fleet_spawn.parse_fleet(bad)


def test_repeated_names_raise():
    with pytest.raises(ValueError, match="repeats"):
        fleet_spawn.parse_fleet("d1:0,0,2;d1:5,5,2")


def test_drones_stacked_on_one_spot_raise_but_stacked_vertically_do_not():
    with pytest.raises(ValueError, match="closer than"):
        fleet_spawn.parse_fleet("d1:0,0,2;d2:0.5,0,2")
    assert len(fleet_spawn.parse_fleet("d1:0,0,1;d2:0,0,2")) == 2


def test_namespaced_params_changes_only_the_namespace():
    original = "namespace: /simple_drone\nmaxForce: 30\nyawLimit: 1.5\n"
    renamed = yaml.safe_load(fleet_spawn.namespaced_params(original, "/d2"))
    assert renamed == {"namespace": "/d2", "maxForce": 30, "yawLimit": 1.5}
    with pytest.raises(ValueError, match="namespace"):
        fleet_spawn.namespaced_params("maxForce: 30\n", "/d2")


def test_without_body_name_drops_only_the_world_wide_lookup():
    urdf = ("<plugin name='simple_drone' filename='libplugin_drone.so'>\n"
            "  <bodyName>base_link</bodyName>\n  <pub_odom>true</pub_odom>\n</plugin>")
    stripped = fleet_spawn.without_body_name(urdf)
    assert "bodyName" not in stripped and "<pub_odom>true</pub_odom>" in stripped
    with pytest.raises(ValueError, match="one <bodyName>"):
        fleet_spawn.without_body_name(stripped)


def test_the_real_xacro_has_exactly_one_body_name():
    project = os.environ.get("SJTU_PROJECT_DIR")
    if not project:
        pytest.skip("SJTU_PROJECT_DIR not set")
    xacro = Path(project) / "sjtu_drone" / "sjtu_drone_description" / "urdf" / "sjtu_drone.urdf.xacro"
    assert xacro.read_text().count("<bodyName>") == 1


URDF = """<?xml version="1.0" ?><robot name="sjtu_drone">
  <link name="base_link"/>
  <gazebo reference="front_cam_link">
    <sensor name="front_camera" type="camera"><update_rate>60</update_rate></sensor>
    <sensor name="front_depth_camera" type="depth"><update_rate>30</update_rate></sensor>
  </gazebo>
  <gazebo reference="bottom_cam_link">
    <sensor name="down_camera" type="camera"><update_rate>15</update_rate></sensor>
  </gazebo>
</robot>"""


def rates(urdf):
    root = fleet_spawn.ET.fromstring(urdf)
    return {s.get("name"): s.find("update_rate").text for s in root.iter("sensor")}


def test_unused_cameras_slow_down_and_depth_is_untouched():
    assert rates(fleet_spawn.with_camera_rates(URDF)) == {
        "front_camera": "10", "front_depth_camera": "30", "down_camera": "1"}


def test_a_renamed_sensor_fails_loudly():
    with pytest.raises(ValueError, match="no sensors named"):
        fleet_spawn.with_camera_rates(URDF, {"rear_camera": 5})


def test_side_camera_rides_on_the_drone_in_its_namespace():
    root = fleet_spawn.ET.fromstring(fleet_spawn.with_side_camera(URDF, "/d2"))
    side = next(s for s in root.iter("sensor") if s.get("name") == "side_camera")
    plugin = side.find("plugin")
    assert plugin.find("ros/namespace").text == "/d2"
    assert "image_raw:=side/image_raw" in [r.text for r in plugin.findall("ros/remapping")]
    assert side.find("pose") is None   # Gazebo ignores it; the joint carries the offset
    joint = next(j for j in root.iter("joint") if j.get("name") == "side_cam_joint")
    assert joint.find("parent").get("link") == "base_link"
    assert joint.find("origin").get("xyz") == fleet_spawn.SIDE_CAMERA_XYZ
    gazebo = next(g for g in root.iter("gazebo") if g.find("sensor[@name='side_camera']") is not None)
    assert gazebo.get("reference") == "side_cam_link"
    assert len(list(root.iter("sensor"))) == 4


def test_spawn_argument_round_trips_through_spawn_drone_format():
    drone = fleet_spawn.parse_fleet("d1:1.5,-2,2,%r" % (math.pi / 2))[0]
    values = [float(v) for v in fleet_spawn.spawn_argument(drone).split(",")]
    assert values == pytest.approx([1.5, -2.0, 2.0, math.pi / 2], abs=1e-4)
