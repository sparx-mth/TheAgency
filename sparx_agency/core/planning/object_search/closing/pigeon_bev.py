"""The two maps the stagnation question is asked with: the occupancy map and a colour map, seen from above.

PIGEON's stagnation prompt (``pigeon_prompts.STAGNATION_BAN``) describes its
first two images: "the goal is a red point on the BEV and colored BEV map"
and a "large green circle near the red point indicates that the robot fails
to approach the goal point". Upstream draws them from its own obstacle map
(``mapping/obstacle_map.py`` ``visualize``, ``mapping/traj_visualizer.py``);
that map is not ported, so the same marks are drawn here on the map this
method does keep:

* the cells: unknown white, observed free pale green, occupied black;
* the path walked, in green, and a green disc wherever the agent stood on
  one spot for two or more consecutive steps, growing by a pixel per step
  up to a radius of 10 -- the "large green circle" of the prompt;
* the agent, a pale blue disc with its heading; the goal, a red point.

The colour map has the same marks over the colours the camera saw: every
measured pixel of a sample of the stored frames is dropped onto its cell,
the highest point below the camera winning, so furniture shows from above
and the ceiling does not.

North (+y) is up. numpy; OpenCV (imported on use) for the marks. Python 3.8 syntax.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

from sparx_agency.core.planning.object_search.closing.pigeon_frame import frame_cloud

_UNKNOWN, _FREE, _OCCUPIED = (255, 255, 255), (200, 255, 200), (0, 0, 0)
_PATH, _AGENT, _GOAL = (0, 255, 0), (15, 192, 255), (200, 0, 0)
#: Upstream's marks, in pixels of the drawn map: path width, agent and goal radius, heading tick, dwell disc.
_PATH_PX, _AGENT_PX, _GOAL_PX, _HEADING_PX = 3, 8, 7, 10
_DWELL_MIN_STEPS, _DWELL_BASE_PX, _DWELL_MAX_PX = 2, 2, 10
#: Margin kept round the observed cells, the longest side drawn (it bounds what the two maps cost in the model's
#: context window), and the most frames a colour map reads.
_MARGIN_M, _LONG_SIDE_PX, _COLOUR_FRAMES = 1.0, 512, 60


class MapView:
    """The observed part of an occupancy grid as an image: which cells, at what scale."""

    def __init__(self, world) -> None:
        self.world = world
        grid = np.asarray(world.grid)
        known = grid != world.values.unknown
        rows, cols = np.flatnonzero(known.any(axis=1)), np.flatnonzero(known.any(axis=0))
        pad = int(math.ceil(_MARGIN_M / world.resolution))
        height, width = grid.shape
        self.y0 = max(0, int(rows[0]) - pad) if len(rows) else 0
        self.y1 = min(height, int(rows[-1]) + pad + 1) if len(rows) else height
        self.x0 = max(0, int(cols[0]) - pad) if len(cols) else 0
        self.x1 = min(width, int(cols[-1]) + pad + 1) if len(cols) else width
        self.scale = max(1, _LONG_SIDE_PX // max(self.y1 - self.y0, self.x1 - self.x0))

    def cells(self) -> np.ndarray:
        """``(h, w, 3)`` uint8 of the cropped cells, one pixel a cell, row 0 at the smallest y."""
        grid = np.asarray(self.world.grid)[self.y0:self.y1, self.x0:self.x1]
        image = np.empty(grid.shape + (3,), dtype=np.uint8)
        image[:] = _UNKNOWN
        image[grid == self.world.values.free] = _FREE
        image[(grid != self.world.values.free) & (grid != self.world.values.unknown)] = _OCCUPIED
        return image

    def pixel(self, xy) -> Tuple[int, int]:
        """The drawn image's ``(column, row)`` of a world point (north up)."""
        gx = (float(xy[0]) - self.world.origin_x) / self.world.resolution - self.x0
        gy = (float(xy[1]) - self.world.origin_y) / self.world.resolution - self.y0
        return int(gx * self.scale), int((self.y1 - self.y0 - gy) * self.scale)

    def drawn(self, cells: np.ndarray, trail: Sequence, pose, goal_xy) -> np.ndarray:
        """``cells`` enlarged, turned north up, with the path, the dwell discs, the agent and the goal."""
        import cv2

        image = np.repeat(np.repeat(cells[::-1], self.scale, axis=0), self.scale, axis=1)
        image = np.ascontiguousarray(image)
        points = [self.pixel(xy) for xy in trail]
        for a, b in zip(points, points[1:]):
            if a != b:
                cv2.line(image, a, b, _PATH, _PATH_PX)
        start = 0
        while start < len(points):                      # a run of steps on one pixel: the agent stood still
            end = start + 1
            while end < len(points) and points[end] == points[start]:
                end += 1
            if end - start >= _DWELL_MIN_STEPS:
                cv2.circle(image, points[start], min(_DWELL_BASE_PX + end - start - _DWELL_MIN_STEPS, _DWELL_MAX_PX),
                           _PATH, -1)
            start = end
        if goal_xy is not None:
            cv2.circle(image, self.pixel(goal_xy), _GOAL_PX, _GOAL, -1)
        here = self.pixel((pose.x, pose.y))
        cv2.circle(image, here, _AGENT_PX, _AGENT, -1)
        tip = (int(here[0] + _HEADING_PX * math.cos(pose.yaw)), int(here[1] - _HEADING_PX * math.sin(pose.yaw)))
        cv2.line(image, here, tip, (0, 0, 0), 3)
        longest = max(image.shape[:2])
        if longest > _LONG_SIDE_PX:                     # a very large map: bounded, so the request's size is too
            shrink = _LONG_SIDE_PX / float(longest)
            image = cv2.resize(image, (max(1, int(image.shape[1] * shrink)), max(1, int(image.shape[0] * shrink))),
                               interpolation=cv2.INTER_AREA)
        return image


def colour_cells(view: MapView, frames: Sequence, floor_z: float, ceiling_m: float) -> np.ndarray:
    """The cropped cells coloured by what the camera saw from ``floor_z`` up to ``ceiling_m`` above it."""
    cells = view.cells()
    world = view.world
    step = max(1, len(frames) // _COLOUR_FRAMES)
    for frame in list(frames)[::step]:
        cloud = frame_cloud(frame, 1.0)
        points = cloud.points[::4, ::4][cloud.measured[::4, ::4]]
        colours = np.asarray(frame.rgb)[::4, ::4][cloud.measured[::4, ::4]]
        keep = (points[:, 2] >= floor_z - 0.1) & (points[:, 2] <= floor_z + ceiling_m)
        points, colours = points[keep], colours[keep]
        gx = np.floor((points[:, 0] - world.origin_x) / world.resolution).astype(np.int64) - view.x0
        gy = np.floor((points[:, 1] - world.origin_y) / world.resolution).astype(np.int64) - view.y0
        inside = (gx >= 0) & (gx < cells.shape[1]) & (gy >= 0) & (gy < cells.shape[0])
        order = np.argsort(points[inside, 2], kind="stable")       # ascending: the highest point is written last
        cells[gy[inside][order], gx[inside][order]] = colours[inside][order]
    return cells


def stagnation_maps(world, frames: Sequence, trail: Sequence, pose, goal_xy,
                    ceiling_m: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """``(map, colour map)`` for the stagnation question, both ``(H, W, 3)`` uint8 RGB with the same marks.

    Args:
        world: The occupancy grid of the storey the agent stands on.
        frames: The stored frames taken on that storey (``pigeon_history.StoredFrame``).
        trail: The ``(x, y)`` the agent stood at, one per step, oldest first.
        pose: The agent's pose now.
        goal_xy: The goal the agent stagnates near.
        ceiling_m: Colours are read up to this far above the floor; the camera's height when None.
    """
    view = MapView(world)
    ceiling = float(ceiling_m if ceiling_m is not None else (frames[0].camera.height_m if frames else 1.0))
    plain = view.drawn(view.cells(), trail, pose, goal_xy)
    coloured = view.drawn(colour_cells(view, frames, float(pose.z), ceiling), trail, pose, goal_xy)
    return plain, coloured
