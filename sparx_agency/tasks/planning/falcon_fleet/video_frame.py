"""Video frames: the fleet map with each drone's trail, planned path and target; and, apart, every camera.

Pure numpy + OpenCV, no ROS, so the layout is tested without a simulator.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

WIDTH = 1280
HEADER_H = 40
MAP_H = 680
FRAME_H = HEADER_H + MAP_H
TILE_W, TILE_H = WIDTH // 2, 360   # one row per drone in the camera video: front, side

UNKNOWN_BGR, FREE_BGR, OCCUPIED_BGR = (128, 128, 128), (245, 245, 245), (25, 25, 25)
DRONE_COLORS_BGR = ((40, 90, 230), (210, 120, 30), (60, 170, 60), (170, 60, 170))
CROP_MARGIN_M = 2.0


@dataclass
class DroneView:
    name: str
    pose: Optional[Tuple[float, float, float]] = None      # world x, y, yaw
    target: Optional[Tuple[float, float]] = None
    front: Optional[np.ndarray] = None                     # BGR
    side: Optional[np.ndarray] = None
    trail: List[Tuple[float, float]] = field(default_factory=list)
    path: Tuple[Tuple[float, float], ...] = ()             # planned waypoints to the target


@dataclass(frozen=True)
class MapFrame:
    grid: np.ndarray            # ternary, row 0 at origin_y
    origin_xy: Tuple[float, float]
    resolution: float


class MapPainter:
    """Crops the map to what is known plus the drones, north up, and maps world points into the crop."""

    def __init__(self, map_frame: MapFrame, drones: Sequence[DroneView]):
        self.m = map_frame
        rows, cols = np.nonzero(map_frame.grid != -1)
        cells = [(c, r) for c, r in zip(cols.tolist(), rows.tolist())]
        cells += [self._cell(d.pose[0], d.pose[1]) for d in drones if d.pose is not None]
        margin = int(CROP_MARGIN_M / map_frame.resolution)
        h, w = map_frame.grid.shape
        if cells:
            xs, ys = zip(*cells)
            self.c0, self.c1 = max(0, min(xs) - margin), min(w, max(xs) + margin + 1)
            self.r0, self.r1 = max(0, min(ys) - margin), min(h, max(ys) + margin + 1)
        else:
            self.c0, self.c1, self.r0, self.r1 = 0, w, 0, h
        crop_w, crop_h = self.c1 - self.c0, self.r1 - self.r0
        self.scale = min(WIDTH / crop_w, MAP_H / crop_h)
        self.offset = ((WIDTH - crop_w * self.scale) / 2, (MAP_H - crop_h * self.scale) / 2)

    def _cell(self, x: float, y: float) -> Tuple[int, int]:
        return (int(math.floor((x - self.m.origin_xy[0]) / self.m.resolution)),
                int(math.floor((y - self.m.origin_xy[1]) / self.m.resolution)))

    def pixel(self, x: float, y: float) -> Tuple[int, int]:
        """Image pixel of a world point; image y grows downward, world y northward."""
        col = (x - self.m.origin_xy[0]) / self.m.resolution - self.c0
        row = (y - self.m.origin_xy[1]) / self.m.resolution - self.r0
        return (int(self.offset[0] + col * self.scale),
                int(self.offset[1] + ((self.r1 - self.r0) - row) * self.scale))

    def background(self) -> np.ndarray:
        crop = self.m.grid[self.r0:self.r1, self.c0:self.c1][::-1]
        colour = np.empty(crop.shape + (3,), np.uint8)
        colour[:] = UNKNOWN_BGR
        colour[crop == 0] = FREE_BGR
        colour[crop == 100] = OCCUPIED_BGR
        size = (max(1, int(colour.shape[1] * self.scale)), max(1, int(colour.shape[0] * self.scale)))
        scaled = cv2.resize(colour, size, interpolation=cv2.INTER_NEAREST)
        canvas = np.zeros((MAP_H, WIDTH, 3), np.uint8)
        canvas[:] = UNKNOWN_BGR
        x0, y0 = int(self.offset[0]), int(self.offset[1])
        canvas[y0:y0 + scaled.shape[0], x0:x0 + scaled.shape[1]] = scaled[:MAP_H - y0, :WIDTH - x0]
        return canvas


def views_frame_height(drone_count: int, side_camera: bool = True) -> int:
    if side_camera:
        return HEADER_H + drone_count * TILE_H
    return HEADER_H + _front_only_tile_size(drone_count)[1]


def _front_only_tile_size(drone_count: int) -> Tuple[int, int]:
    """One row of front cameras; 3:2 like the Rooster's 540x360, height kept even for the codec."""
    width = WIDTH // drone_count
    return width, (width * 2 // 3) // 2 * 2


def compose_frame(map_frame: Optional[MapFrame], drones: List[DroneView], t_s: float, title: str) -> np.ndarray:
    frame = np.zeros((FRAME_H, WIDTH, 3), np.uint8)
    _header(frame, title, t_s)
    frame[HEADER_H:] = _map_panel(map_frame, drones)
    return frame


def compose_views_frame(drones: List[DroneView], t_s: float, title: str, side_camera: bool = True) -> np.ndarray:
    frame = np.zeros((views_frame_height(len(drones), side_camera), WIDTH, 3), np.uint8)
    _header(frame, title, t_s)
    for index, drone in enumerate(drones):
        colour = DRONE_COLORS_BGR[index % len(DRONE_COLORS_BGR)]
        if not side_camera:
            w, h = _front_only_tile_size(len(drones))
            frame[HEADER_H:HEADER_H + h, index * w:(index + 1) * w] = _tile(drone.front, drone.name, colour, (w, h))
            continue
        y0 = HEADER_H + index * TILE_H
        for slot, (image, label) in enumerate(((drone.front, "front"), (drone.side, "side"))):
            frame[y0:y0 + TILE_H, slot * TILE_W:(slot + 1) * TILE_W] = _tile(image, "%s %s" % (drone.name, label), colour)
    return frame


def _header(frame: np.ndarray, title: str, t_s: float) -> None:
    cv2.putText(frame, "%s   t = %5.1f s" % (title, t_s), (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)


def _map_panel(map_frame: Optional[MapFrame], drones: List[DroneView]) -> np.ndarray:
    if map_frame is None:
        panel = np.full((MAP_H, WIDTH, 3), UNKNOWN_BGR, np.uint8)
        cv2.putText(panel, "waiting for the first map", (40, MAP_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 255), 2, cv2.LINE_AA)
        return panel
    painter = MapPainter(map_frame, drones)
    panel = painter.background()
    for index, drone in enumerate(drones):
        colour = DRONE_COLORS_BGR[index % len(DRONE_COLORS_BGR)]
        if len(drone.trail) > 1:
            trail = np.array([painter.pixel(x, y) for x, y in drone.trail], np.int32)
            cv2.polylines(panel, [trail], False, _faded(colour), 2, cv2.LINE_AA)
        if drone.pose is not None and drone.path:
            route = np.array([painter.pixel(*drone.pose[:2])] + [painter.pixel(x, y) for x, y in drone.path], np.int32)
            cv2.polylines(panel, [route], False, colour, 1, cv2.LINE_AA)
        if drone.target is not None:
            tx, ty = painter.pixel(*drone.target)
            cv2.drawMarker(panel, (tx, ty), colour, cv2.MARKER_TILTED_CROSS, 18, 3)
        if drone.pose is not None:
            x, y, yaw = drone.pose
            px, py = painter.pixel(x, y)
            hx, hy = painter.pixel(x + 0.8 * math.cos(yaw), y + 0.8 * math.sin(yaw))
            cv2.line(panel, (px, py), (hx, hy), colour, 3, cv2.LINE_AA)
            cv2.circle(panel, (px, py), 8, colour, -1, cv2.LINE_AA)
            cv2.putText(panel, drone.name, (px + 10, py - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2,
                        cv2.LINE_AA)
    return panel


def _faded(colour) -> Tuple[int, int, int]:
    """Halfway to white: the trail sits under the live path and marker without hiding them."""
    return tuple(int((c + 255) / 2) for c in colour)


def _tile(image: Optional[np.ndarray], label: str, colour, size: Tuple[int, int] = (TILE_W, TILE_H)) -> np.ndarray:
    width, height = size
    if image is None:
        tile = np.full((height, width, 3), 40, np.uint8)
        cv2.putText(tile, "no image", (width // 6, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
    else:
        tile = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    cv2.rectangle(tile, (0, 0), (width - 1, 24), colour, -1)
    cv2.putText(tile, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return tile
