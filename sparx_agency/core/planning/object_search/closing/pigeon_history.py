"""Every frame of the episode, kept: the image, the depth and where the camera stood.

PIGEON registers each step's RGB, depth and camera pose for the whole
episode (``FusionPointCloudMap.register_image``,
``pigeon/mapping/fusion_pointcloud_map.py`` lines 322-337) and reads them
back three ways, all of which the closing replicates:

* the frames taken at an object's viewpoints are shown to the verifier
  together (multi-view confirmation);
* before a STOP, the object's cloud is projected into every stored frame and
  compared with that frame's depth (``pigeon_final_check``);
* when the agent stagnates near a goal, the frames that see the goal are
  shown to the model with the goal marked (``pigeon_stagnation``).

A frame is named by the step it was taken at. The arrays are copied when
stored -- what a simulator does with its buffers afterwards is its own
business -- so an episode of ``N`` steps holds ``N`` images and depth maps:
about 2.1 MB a step at 640x480 (0.9 MB RGB, 1.2 MB float32 depth), released
with the closing at the next reset.

numpy; Python 3.8 syntax.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from sparx_agency.core.planning.objnav.camera_geometry import project_to_image, world_T_camera_optical

#: Half-width, in pixels, of the depth patch a point's visibility is judged on (upstream's ``_project_to_uv``).
_PATCH_PX = 10
#: How much farther than the patch's farthest reading a point may lie and still count as seen (same function).
_OCCLUSION_SLACK_M = 0.5


@dataclass(frozen=True)
class StoredFrame:
    """One step's observation.

    Attributes:
        image_id: The step the frame was taken at.
        rgb: ``(H, W, 3)`` uint8.
        depth_m: ``(H, W)`` metres; not finite, or outside the sensor's range, where nothing was measured.
        pose: The agent's pose (``AgentPose``).
        camera: The camera (``CameraSpec``: intrinsics, height, depth range).
        position: ``(3,)`` the camera's position in the world.
        floor_id: The storey the agent stood on.
    """

    image_id: int
    rgb: np.ndarray
    depth_m: np.ndarray
    pose: Any
    camera: Any
    position: np.ndarray
    floor_id: Any = None

    def project(self, points) -> Tuple[np.ndarray, np.ndarray]:
        """``(pixels, depth)`` of world ``points`` in this frame: ``(N, 2)`` float ``(u, v)`` and ``(N,)`` metres along the optical axis."""
        return project_to_image(np.asarray(points, dtype=np.float64).reshape(-1, 3), self.camera, self.pose)

    def pixel_of(self, xyz, margin_px: int = 0, visible: bool = True) -> Optional[Tuple[int, int]]:
        """The pixel ``(u, v)`` a world point falls on, or None when it is behind the camera, off the frame or hidden.

        Upstream's ``_project_to_uv`` (``planner/vlm_object_planner.py``
        lines 199-258): the point must lie in front of the camera and at
        least ``margin_px`` inside the frame. With ``visible`` -- upstream's
        depth test -- it must also be no farther than the sensor reaches
        and not behind what the depth image shows around that pixel.
        """
        pixels, depth = self.project([xyz])
        z = float(depth[0])
        if not np.isfinite(pixels).all() or not np.isfinite(z) or z <= 1e-3:
            return None
        u, v = int(round(float(pixels[0, 0]))), int(round(float(pixels[0, 1])))
        height, width = self.depth_m.shape
        if u < margin_px or u >= width - margin_px or v < margin_px or v >= height - margin_px:
            return None
        if not visible:
            return u, v
        distance = float(np.linalg.norm(np.asarray(xyz, dtype=np.float64) - self.position))
        if distance > float(self.camera.max_depth_m) + _OCCLUSION_SLACK_M:
            return None
        patch = self.depth_m[max(0, v - _PATCH_PX):v + _PATCH_PX + 1, max(0, u - _PATCH_PX):u + _PATCH_PX + 1]
        # A reading beyond the sensor's range (not finite here) is open space at least that far away.
        farthest = float(np.max(np.where(np.isfinite(patch), patch, float(self.camera.max_depth_m))))
        if farthest <= float(self.camera.min_depth_m) or distance > farthest + _OCCLUSION_SLACK_M:
            return None
        return u, v


class FrameHistory:
    """The episode's frames, by step."""

    def __init__(self) -> None:
        self._frames: Dict[int, StoredFrame] = {}

    def __len__(self) -> int:
        return len(self._frames)

    def add(self, obs, floor_id: Any = None) -> StoredFrame:
        """Keep ``obs`` under its step; a step stored twice keeps the first frame."""
        step = int(obs.step)
        if step not in self._frames:
            position = world_T_camera_optical(obs.pose, obs.camera)[:3, 3].copy()
            self._frames[step] = StoredFrame(step, np.array(obs.rgb, copy=True), np.array(obs.depth_m, copy=True),
                                             obs.pose, obs.camera, position, floor_id)
        return self._frames[step]

    def get(self, image_id: int) -> Optional[StoredFrame]:
        return self._frames.get(int(image_id))

    def rgb(self, image_id: int) -> Optional[np.ndarray]:
        frame = self.get(image_id)
        return None if frame is None else frame.rgb

    def frames(self, floor_id: Any = None) -> List[StoredFrame]:
        """Every frame in step order; those taken on storey ``floor_id`` when given."""
        return [frame for _, frame in sorted(self._frames.items())
                if floor_id is None or frame.floor_id is None or frame.floor_id == floor_id]

    def recent(self, count: int) -> List[StoredFrame]:
        """The latest ``count`` frames, newest first."""
        return [self._frames[step] for step in sorted(self._frames, reverse=True)[:max(0, int(count))]]

    def megabytes(self) -> float:
        return sum(frame.rgb.nbytes + frame.depth_m.nbytes for frame in self._frames.values()) / 1e6
