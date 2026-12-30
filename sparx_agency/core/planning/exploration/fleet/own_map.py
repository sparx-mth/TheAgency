"""One drone's own 2.5D map in the fleet's shared frame, and the patches it shares.

A flying drone is mapped through ObservedMap's ground-robot model: the floor is
z = 0, the camera is `altitude` above it and `camera_offset_forward_m` ahead of
the body. Body roll and pitch are ignored; at exploration speeds they stay small.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from types import SimpleNamespace
from typing import Optional, Tuple

import numpy as np

from sparx_agency.core.common.types import Intrinsics
from sparx_agency.core.planning.environment import OccupancyGrid2D, OccupancyGrid2DParams
from sparx_agency.core.planning.exploration.fleet.grid_merge import SharedGrid, changed_patch
from sparx_agency.core.planning.exploration.fleet.messages import GridPatch
from sparx_agency.core.planning.objnav.types.camera import CameraSpec
from sparx_agency.core.planning.objnav.types.pose import AgentPose

Box = Tuple[float, float, float, float]
from sparx_agency.core.planning.object_search.world_model.observed_map import ObservedMap


@dataclass(frozen=True)
class FleetMapSettings:
    """The mission area every drone maps into: one corner, one size, one resolution.

    No target is placed within the camera's range + 1 m of the edge (OwnMap maps nothing there), so
    the area must extend that far (11 m on SJTU) beyond anywhere worth exploring."""
    origin_xy: Tuple[float, float]
    size_m: float
    resolution_m: float = 0.1
    stride: int = 4
    band_top_m: float = 1.6
    body_radius_m: float = 0.3
    camera_offset_forward_m: float = 0.2
    explore_box: Optional[Box] = None   # (x_min, y_min, x_max, y_max): plan and score only inside it

    def __post_init__(self):
        for name in ("size_m", "resolution_m", "band_top_m", "body_radius_m"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError("%s must be positive and finite" % name)
        if type(self.stride) is not int or self.stride <= 0:
            raise ValueError("stride must be a positive integer")
        if self.explore_box is not None:
            x_min, y_min, x_max, y_max = self.explore_box
            ox, oy = self.origin_xy
            if not (ox <= x_min < x_max <= ox + self.size_m and oy <= y_min < y_max <= oy + self.size_m):
                raise ValueError("explore_box must be a non-empty box inside the map")

    @property
    def shape(self) -> Tuple[int, int]:
        side = int(round(self.size_m / self.resolution_m))
        return side, side

    def grid_params(self) -> OccupancyGrid2DParams:
        return OccupancyGrid2DParams(self.resolution_m, self.origin_xy[0], self.origin_xy[1], "world")

    def empty_shared_grid(self) -> SharedGrid:
        return SharedGrid(self.shape, self.grid_params())


@dataclass(frozen=True)
class BodyPose:
    """Ground-truth body pose in the world frame; yaw CCW from +x, radians."""
    x: float
    y: float
    z: float
    yaw: float


def normalize_depth(depth_m: np.ndarray, min_depth_m: float, max_depth_m: float) -> np.ndarray:
    """Simulator depth to the repo convention: too near is NaN, beyond range is +inf."""
    depth = np.asarray(depth_m, dtype=np.float32).copy()
    too_near = depth <= min_depth_m   # Gazebo reports below the near clip as -inf
    too_far = depth >= max_depth_m    # and beyond the far clip as +inf
    depth[too_near] = np.nan
    depth[too_far] = np.inf
    return depth


class OwnMap:

    def __init__(self, drone_id: str, settings: FleetMapSettings):
        self.drone_id = drone_id
        self.settings = settings
        self.observed = ObservedMap(size_m=settings.size_m, resolution_m=settings.resolution_m,
                                    stride=settings.stride, body_height_m=settings.band_top_m,
                                    body_radius_m=settings.body_radius_m, origin_xy=settings.origin_xy)
        self.world: Optional[OccupancyGrid2D] = None
        self._sent: Optional[np.ndarray] = None
        self._step = 0
        self.frames_skipped_at_edge = 0

    def integrate(self, depth_m: np.ndarray, body: BodyPose, intrinsics: Intrinsics,
                  min_depth_m: float, max_depth_m: float) -> OccupancyGrid2D:
        if body.z <= 0:
            raise ValueError("altitude must be above the floor, got z=%r" % body.z)
        offset = self.settings.camera_offset_forward_m
        camera_pose = AgentPose(body.x + offset * math.cos(body.yaw), body.y + offset * math.sin(body.yaw),
                                0.0, body.yaw, 0.0)
        if self.world is not None and self._too_near_edge(camera_pose.x, camera_pose.y, max_depth_m):
            self.frames_skipped_at_edge += 1   # ObservedMap would raise; keep flying on the map we have
            return self.world
        camera = CameraSpec(intrinsics, body.z, min_depth_m, max_depth_m)
        observation = SimpleNamespace(pose=camera_pose, camera=camera, step=self._step,
                                      depth_m=normalize_depth(depth_m, min_depth_m, max_depth_m))
        self._step += 1
        self.world = self.observed.update(observation)
        return self.world

    def _too_near_edge(self, x: float, y: float, max_depth_m: float) -> bool:
        half = self.settings.size_m / 2
        inner = half - max_depth_m
        return (abs(x - self.settings.origin_xy[0] - half) > inner
                or abs(y - self.settings.origin_xy[1] - half) > inner)

    def mark_blocked(self, body: BodyPose, heading: float, ahead_m: float) -> None:
        """The drone pushed toward `heading` and did not move: something the camera missed is there."""
        pose = AgentPose(body.x, body.y, 0.0, heading, 0.0)
        self.observed.notify_blocked(SimpleNamespace(pose=pose, step=self._step), ahead_m)

    def patch(self, stamp_s: float) -> Optional[GridPatch]:
        """What changed since the last patch; None before the first map or when nothing did."""
        if self.world is None:
            return None
        current = np.asarray(self.world.grid, dtype=np.int8)
        sent = changed_patch(self.drone_id, stamp_s, self.settings.resolution_m, self._sent, current)
        if sent is not None:
            self._sent = current.copy()
        return sent
