import math

import numpy as np

from sparx_agency.tasks.planning.falcon_fleet.video_frame import (
    DRONE_COLORS_BGR, FRAME_H, HEADER_H, MAP_H, OCCUPIED_BGR, TILE_W, WIDTH, DroneView, MapFrame, MapPainter,
    compose_frame)


def room():
    grid = np.full((200, 200), -1, np.int8)
    grid[50:150, 50:150] = 0
    grid[50:150, 50] = 100
    return MapFrame(grid, (-10.0, -10.0), 0.1)


def test_frame_size_is_fixed_and_even_for_the_codec():
    frame = compose_frame(room(), [DroneView("d1"), DroneView("d2")], 12.0, "sharing on")
    assert frame.shape == (FRAME_H, WIDTH, 3)
    assert FRAME_H % 2 == 0 and WIDTH % 2 == 0


def test_north_is_up_and_east_is_right():
    painter = MapPainter(room(), [])
    west, east = painter.pixel(-4.0, 0.0), painter.pixel(4.0, 0.0)
    south, north = painter.pixel(0.0, -4.0), painter.pixel(0.0, 4.0)
    assert east[0] > west[0] and north[1] < south[1]


def test_drone_marker_is_drawn_where_the_drone_is():
    drone = DroneView("d1", pose=(0.0, 0.0, 0.0))
    frame = compose_frame(room(), [drone], 0.0, "")
    px, py = MapPainter(room(), [drone]).pixel(0.0, 0.0)
    assert tuple(frame[HEADER_H + py, px]) == DRONE_COLORS_BGR[0]


def test_the_wall_is_drawn_dark():
    painter = MapPainter(room(), [])
    px, py = painter.pixel(-10.0 + 50 * 0.1 + 0.05, 0.0)
    assert tuple(painter.background()[py, px + 1]) == OCCUPIED_BGR


def test_camera_tiles_are_placed_per_drone_and_missing_images_do_not_fail():
    red = np.zeros((360, 640, 3), np.uint8)
    red[:] = (0, 0, 255)
    frame = compose_frame(None, [DroneView("d1", front=red), DroneView("d2")], 0.0, "")
    tile_row = HEADER_H + MAP_H + 120
    assert tuple(frame[tile_row, TILE_W // 2]) == (0, 0, 255)
    assert tuple(frame[tile_row, 3 * TILE_W + TILE_W // 2]) != (0, 0, 255)
