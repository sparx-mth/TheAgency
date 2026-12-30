"""Exact depth for a Sphera camera, ray cast through a Voxel Mapper scan instead of estimated by DA3.

A scan is Sphera's Voxel Mapper output folder (metadata.txt + scan.ply of occupied voxel centres), in the
sphera/state frame. The GT bridge frame the fleet flies in is that frame with x and y negated.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt

from sparx_agency.robots.ROBOTICAN.fleet_shim import Pinhole

MIN_STEP_VOXELS = 0.2
MAX_STEPS = 96


@dataclass(frozen=True)
class VoxelScan:
    occupied: np.ndarray        # (z, y, x) bool
    clearance_m: np.ndarray     # (z, y, x) distance to the nearest occupied voxel centre
    corner: Tuple[float, float, float]   # x, y, z of the grid's minimum corner, sphera/state frame
    voxel_m: float


def _metadata(path: str) -> dict:
    text = open(path).read()
    centre = [float(v) for v in re.search(r"Center \(m\): X=(\S+) Y=(\S+) Z=(\S+)", text).groups()]
    extents = [float(v) for v in re.search(r"Extents \(m\): X=(\S+) Y=(\S+) Z=(\S+)", text).groups()]
    voxel = float(re.search(r"VoxelSize \(m\): (\S+)", text).group(1))
    return {"centre": centre, "extents": extents, "voxel": voxel}


def load_scan(scan_dir: str) -> VoxelScan:
    meta = _metadata(os.path.join(scan_dir, "metadata.txt"))
    raw = open(os.path.join(scan_dir, "scan.ply"), "rb").read()
    points = np.frombuffer(raw[raw.index(b"end_header\n") + len(b"end_header\n"):], dtype="<f4").reshape(-1, 3)
    voxel = meta["voxel"]
    corner = tuple(c - e / 2 for c, e in zip(meta["centre"], meta["extents"]))
    shape = tuple(int(round(e / voxel)) for e in reversed(meta["extents"]))   # z, y, x
    index = np.floor((points - np.array(corner)) / voxel).astype(np.int64)[:, ::-1]
    inside = np.all((index >= 0) & (index < np.array(shape)), axis=1)
    occupied = np.zeros(shape, bool)
    occupied[tuple(index[inside].T)] = True
    return from_occupancy(occupied, corner, voxel)


def load_packed_scan(npz_path: str) -> VoxelScan:
    """A scan packed as bits (falcon_fleet's pack_scan.py): occupied_bits, shape (z, y, x), corner, voxel_m."""
    with np.load(npz_path) as packed:
        shape = tuple(int(v) for v in packed["shape"])
        bits = np.unpackbits(packed["occupied_bits"], count=int(np.prod(shape)))
        corner = tuple(float(v) for v in packed["corner"])
        voxel_m = float(packed["voxel_m"])
    return from_occupancy(bits.reshape(shape).astype(bool), corner, voxel_m)


def from_occupancy(occupied: np.ndarray, corner: Tuple[float, float, float], voxel_m: float) -> VoxelScan:
    clearance = (distance_transform_edt(~occupied) * voxel_m).astype(np.float32)
    return VoxelScan(occupied, clearance, corner, voxel_m)


def bridge_to_scan(x: float, y: float, z: float, yaw: float) -> Tuple[float, float, float, float]:
    """The GT bridge frame is sphera/state turned half a turn about z."""
    return -x, -y, z, yaw + math.pi


def camera_in_scan(body_x: float, body_y: float, camera_z: float, yaw: float,
                   forward_m: float) -> Tuple[float, float, float, float]:
    """Where the fleet map puts the camera (forward_m ahead of the body, bridge frame), in the scan frame."""
    return bridge_to_scan(body_x + forward_m * math.cos(yaw), body_y + forward_m * math.sin(yaw), camera_z, yaw)


def segment_clear(scan: VoxelScan, start_xyz, end_xyz, end_margin_m: float) -> bool:
    """No occupied voxel on the segment, scan frame, except within end_margin_m of the end: an object
    stands on the floor and may lean on a wall."""
    start, end = np.asarray(start_xyz, np.float64), np.asarray(end_xyz, np.float64)
    length = float(np.linalg.norm(end - start))
    if length <= end_margin_m:
        return True
    steps = np.arange(0.0, length - end_margin_m, scan.voxel_m / 2)
    points = start + (end - start) * (steps / length)[:, None]
    index = np.floor((points - np.asarray(scan.corner)) / scan.voxel_m).astype(np.int64)
    inside = np.all((index >= 0) & (index < np.array(scan.occupied.shape[::-1])), axis=1)
    index = index[inside]
    return not scan.occupied[index[:, 2], index[:, 1], index[:, 0]].any()


def render_depth(scan: VoxelScan, cam: Pinhole, camera_xyz: Tuple[float, float, float], yaw: float,
                 max_range_m: float) -> np.ndarray:
    """Z-depth (m) per pixel for a level camera looking along yaw; +inf where nothing is hit within range."""
    u, v = np.meshgrid(np.arange(cam.width, dtype=np.float32), np.arange(cam.height, dtype=np.float32))
    right, down = (u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy
    forward_xy = np.array([math.cos(yaw), math.sin(yaw)], np.float32)
    left_xy = np.array([-math.sin(yaw), math.cos(yaw)], np.float32)
    rays = np.stack([forward_xy[0] - right * left_xy[0], forward_xy[1] - right * left_xy[1], -down], -1).reshape(-1, 3)
    norm = np.linalg.norm(rays, axis=1)
    rays /= norm[:, None]
    hit_range = _march(scan, np.asarray(camera_xyz, np.float32), rays, max_range_m)
    return (hit_range / norm).reshape(cam.height, cam.width).astype(np.float32)   # range along the ray -> z-depth


def _march(scan: VoxelScan, origin: np.ndarray, rays: np.ndarray, max_range_m: float) -> np.ndarray:
    """Sphere tracing on the clearance field: each step is as long as the nearest surface is far."""
    corner = np.asarray(scan.corner, np.float32)
    limits = np.array(scan.occupied.shape[::-1])
    half_diagonal_m = 0.5 * math.sqrt(3) * scan.voxel_m
    travelled = np.zeros(len(rays), np.float32)
    hit = np.full(len(rays), np.inf, np.float32)
    live = np.arange(len(rays))
    for _ in range(MAX_STEPS):
        if live.size == 0:
            break
        points = origin + rays[live] * travelled[live, None]
        index = np.floor((points - corner) / scan.voxel_m).astype(np.int64)
        inside = np.all((index >= 0) & (index < limits), axis=1)
        live, index = live[inside], index[inside]
        clearance = scan.clearance_m[index[:, 2], index[:, 1], index[:, 0]]
        landed = clearance == 0
        hit[live[landed]] = travelled[live[landed]]
        live, clearance = live[~landed], clearance[~landed]
        travelled[live] += np.maximum(clearance - half_diagonal_m, MIN_STEP_VOXELS * scan.voxel_m)
        live = live[travelled[live] <= max_range_m]
    return hit
