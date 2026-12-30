"""The names in ``topics.py``, for any drone namespace in a multi-drone world.

``topics.py`` stays the single-drone constants file; this composes the same
leaves under another namespace (``/d1``, ``/d2``) and is pinned against those
constants by ``tests/test_drone_topics.py``.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DroneTopics:
    namespace: str
    cmd_vel: str
    takeoff: str
    land: str
    posctrl: str
    odom: str
    state: str
    bumper_states: str
    front_image: str
    front_camera_info: str
    front_depth_image: str
    front_depth_camera_info: str
    frame_odom: str
    frame_base_link: str

    @classmethod
    def for_namespace(cls, namespace: str) -> "DroneTopics":
        if not namespace.startswith("/") or namespace == "/" or namespace.endswith("/"):
            raise ValueError("namespace must look like '/name', got %r" % namespace)
        prefix = namespace.lstrip("/")
        return cls(
            namespace=namespace,
            cmd_vel=namespace + "/cmd_vel",
            takeoff=namespace + "/takeoff",
            land=namespace + "/land",
            posctrl=namespace + "/posctrl",
            odom=namespace + "/odom",
            state=namespace + "/state",
            bumper_states=namespace + "/bumper_states",
            front_image=namespace + "/front/image_raw",
            front_camera_info=namespace + "/front/camera_info",
            front_depth_image=namespace + "/front_depth/depth/image_raw",
            front_depth_camera_info=namespace + "/front_depth/depth/camera_info",
            frame_odom=prefix + "/odom",
            frame_base_link=prefix + "/base_link",
        )
