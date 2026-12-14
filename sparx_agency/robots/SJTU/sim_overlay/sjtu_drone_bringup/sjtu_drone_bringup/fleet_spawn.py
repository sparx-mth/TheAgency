"""Parse SJTU_DRONES into per-drone namespaces and spawn poses; no ROS imports.

Format: ``name:x,y,z[,yaw];name:x,y,z[,yaw]`` in the Gazebo world frame, e.g.
``d1:1,1,2;d2:4,1,2,3.14``. Unlike a single drone's SJTU_DRONE_SPAWN, a bad
fleet spec raises: two drones silently stacked on one default pose collide.
"""
import math
import re
import xml.etree.ElementTree as ET
from collections import namedtuple

import yaml

DroneSpec = namedtuple("DroneSpec", "namespace x y z yaw")

# Two airframes 0.52 m across (quadrotor_4.stl) need more than that between centres.
MIN_SPAWN_SEPARATION_M = 0.8
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def parse_fleet(text):
    entries = [entry.strip() for entry in str(text).split(";") if entry.strip()]
    if not entries:
        raise ValueError("SJTU_DRONES is empty")
    fleet = [_parse_entry(entry) for entry in entries]
    names = [drone.namespace for drone in fleet]
    if len(set(names)) != len(names):
        raise ValueError("SJTU_DRONES repeats a drone name: %s" % names)
    for i, a in enumerate(fleet):
        for b in fleet[i + 1:]:
            if math.hypot(a.x - b.x, a.y - b.y) < MIN_SPAWN_SEPARATION_M and abs(a.z - b.z) < 0.3:
                raise ValueError("%s and %s spawn closer than %.1f m" % (a.namespace, b.namespace,
                                                                          MIN_SPAWN_SEPARATION_M))
    return tuple(fleet)


def _parse_entry(entry):
    name, sep, pose = entry.partition(":")
    name = name.strip()
    if not sep or not _NAME.match(name):
        raise ValueError("expected name:x,y,z[,yaw], got %r" % entry)
    try:
        values = [float(v) for v in pose.replace(" ", "").split(",") if v != ""]
    except ValueError:
        raise ValueError("non-numeric pose in %r" % entry) from None
    if len(values) not in (3, 4) or not all(math.isfinite(v) for v in values):
        raise ValueError("expected 3 or 4 finite numbers in %r" % entry)
    x, y, z = values[:3]
    yaw = values[3] if len(values) == 4 else 0.0
    return DroneSpec("/" + name, x, y, z, yaw)


def namespaced_params(params_yaml_text, namespace):
    """drone.yaml with its namespace replaced; the xacro bakes it into every plugin."""
    params = yaml.safe_load(params_yaml_text)
    if not isinstance(params, dict) or "namespace" not in params:
        raise ValueError("drone params have no 'namespace' key")
    params["namespace"] = namespace
    return yaml.safe_dump(params, sort_keys=False)


_BODY_NAME = re.compile(r"\s*<bodyName>[^<]*</bodyName>")


def without_body_name(robot_description):
    """The URDF with the drone plugin's <bodyName> removed.

    plugin_drone.cpp resolves bodyName with world->EntityByName, a world-wide
    lookup: with two drones every plugin finds the first drone's base_link and
    they all fly that one body. Without it the plugin takes _model->GetLink(),
    its own model's link.
    """
    stripped, count = _BODY_NAME.subn("", robot_description)
    if count != 1:
        raise ValueError("expected one <bodyName> in the drone URDF, found %d" % count)
    return stripped


# Gazebo renders every camera on the CPU in one thread here, so each Hz a camera
# nobody reads is taken from the depth the mapper needs (3.4 Hz with two drones).
FLEET_CAMERA_RATES_HZ = {"front_camera": 10, "down_camera": 1}

# Above and to the right of the drone, looking back at it and down: high enough
# to clear most furniture, close enough that a corridor wall rarely sits between.
# A fixed joint, not a sensor <pose>: Gazebo drops a pose given in a URDF <gazebo> sensor.
SIDE_CAMERA_XYZ = "0 -1.6 1.3"
SIDE_CAMERA_RPY = "0 0.68 1.5708"


def with_camera_rates(robot_description, rates_hz=None):
    """The URDF with the named sensors' <update_rate> replaced."""
    rates_hz = FLEET_CAMERA_RATES_HZ if rates_hz is None else rates_hz
    root = ET.fromstring(robot_description)
    found = set()
    for sensor in root.iter("sensor"):
        name = sensor.get("name")
        if name in rates_hz:
            sensor.find("update_rate").text = str(rates_hz[name])
            found.add(name)
    missing = set(rates_hz) - found
    if missing:
        raise ValueError("drone URDF has no sensors named %s" % sorted(missing))
    return ET.tostring(root, encoding="unicode")


def with_side_camera(robot_description, namespace, width=320, height=240, rate_hz=5):
    """The URDF plus a camera that rides with the drone and films it from the side, for videos."""
    root = ET.fromstring(robot_description)
    ET.SubElement(root, "link", name="side_cam_link")
    joint = ET.SubElement(root, "joint", name="side_cam_joint", type="fixed")
    ET.SubElement(joint, "origin", xyz=SIDE_CAMERA_XYZ, rpy=SIDE_CAMERA_RPY)
    ET.SubElement(joint, "parent", link="base_link")
    ET.SubElement(joint, "child", link="side_cam_link")
    gazebo = ET.SubElement(root, "gazebo", reference="side_cam_link")
    sensor = ET.SubElement(gazebo, "sensor", name="side_camera", type="camera")
    ET.SubElement(sensor, "always_on").text = "1"
    ET.SubElement(sensor, "update_rate").text = str(rate_hz)
    camera = ET.SubElement(sensor, "camera")
    ET.SubElement(camera, "horizontal_fov").text = "1.4"
    image = ET.SubElement(camera, "image")
    ET.SubElement(image, "width").text = str(width)
    ET.SubElement(image, "height").text = str(height)
    ET.SubElement(image, "format").text = "R8G8B8"
    clip = ET.SubElement(camera, "clip")
    ET.SubElement(clip, "near").text = "0.1"
    ET.SubElement(clip, "far").text = "40"
    plugin = ET.SubElement(sensor, "plugin", name="camera_side", filename="libgazebo_ros_camera.so")
    ros = ET.SubElement(plugin, "ros")
    ET.SubElement(ros, "namespace").text = namespace
    ET.SubElement(ros, "remapping").text = "image_raw:=side/image_raw"
    ET.SubElement(ros, "remapping").text = "camera_info:=side/camera_info"
    ET.SubElement(plugin, "frame_name").text = namespace.strip("/") + "/side_cam"
    ET.SubElement(plugin, "camera_name").text = "side"
    return ET.tostring(root, encoding="unicode")


def spawn_argument(drone):
    return "%g,%g,%g,%g" % (drone.x, drone.y, drone.z, drone.yaw)
