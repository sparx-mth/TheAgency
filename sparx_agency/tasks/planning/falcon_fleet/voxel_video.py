"""Render a run's logged depth (depth_logger_node) as a 3D voxel video: voxels.mp4 + voxels_final.png.

  python -m sparx_agency.tasks.planning.falcon_fleet.voxel_video RUN_DIR [--resolution 0.1] [--max-z 2.4]

Each voxel is coloured by the drone that saw it first and shaded by height; the view orbits slowly.
--follow R1 instead flies a chase camera behind one drone: voxels_follow_R1.mp4.
"""
from __future__ import annotations

import argparse
import glob
import math
import os
from dataclasses import dataclass
from typing import Dict, List

import cv2
import numpy as np
import yaml

from sparx_agency.core.planning.exploration.fleet.own_map import BodyPose
from sparx_agency.tasks.planning.falcon_fleet.voxel_map import DepthCamera, VoxelMap, depth_to_world

WIDTH, HEIGHT = 1280, 720
PLAYBACK_FPS = 10
DRONE_BGR = [(224, 125, 37), (48, 114, 244), (148, 184, 0), (0, 166, 242), (172, 127, 238)]
ELEVATION_DEG = 20.0   # low, close to the drones' own eye line, so walls stand up rather than lie flat
ORBIT_RAD_PER_FRAME = math.radians(0.4)
FLOOR_TOP_M = 0.25   # voxels below are floor, drawn pale so the walls read


@dataclass
class DroneFrames:
    name: str
    t: np.ndarray
    pose: np.ndarray
    depth: np.ndarray
    camera: DepthCamera


def load_drones(run_dir: str, forward_offset_m: float) -> List[DroneFrames]:
    drones = []
    for directory in sorted(glob.glob(os.path.join(run_dir, "depth_*"))):
        chunks = [np.load(p) for p in sorted(glob.glob(os.path.join(directory, "chunk_*.npz")))]
        if not chunks:
            continue
        fx, fy, cx, cy = chunks[0]["fx_fy_cx_cy"]
        camera = DepthCamera(fx, fy, cx, cy, forward_offset_m).decimated(int(chunks[0]["step"]))
        drones.append(DroneFrames(os.path.basename(directory)[len("depth_"):],
                                  np.concatenate([c["t"] for c in chunks]),
                                  np.concatenate([c["pose"] for c in chunks]),
                                  np.concatenate([c["depth"] for c in chunks]).astype(np.float32), camera))
    return drones


def run_settings(run_dir: str):
    """(forward offset, max depth range) from the run's config.yaml, or the fleet defaults."""
    path = os.path.join(run_dir, "config.yaml")
    cfg = yaml.safe_load(open(path)) if os.path.exists(path) else {}
    forward = (cfg.get("map") or {}).get("camera_offset_forward_m", 0.2)
    max_range = (cfg.get("depth") or {}).get("max_range_m", 6.0)
    return float(forward), float(max_range)


class OrbitView:
    """Orthographic view of the voxel cloud's bounding box, turning about its vertical centre line."""

    def __init__(self, centres: np.ndarray, elevation_deg: float):
        self.centre = centres.mean(axis=0) if len(centres) else np.zeros(3)
        self.elevation = math.radians(elevation_deg)
        extent = max(np.ptp(centres[:, :2], axis=0).max() if len(centres) else 10.0, 1.0)
        tall = np.ptp(centres[:, 2]) if len(centres) else 0.0
        screen_height = extent * math.sin(self.elevation) + tall * math.cos(self.elevation)
        self.scale = 0.9 * min(WIDTH / extent, HEIGHT / max(screen_height, 1.0))

    def project(self, points: np.ndarray, azimuth: float):
        p = points - self.centre
        right = p[:, 0] * math.cos(azimuth) - p[:, 1] * math.sin(azimuth)
        toward = p[:, 0] * math.sin(azimuth) + p[:, 1] * math.cos(azimuth)
        up = p[:, 2] * math.cos(self.elevation) + toward * math.sin(self.elevation)
        nearness = -toward * math.cos(self.elevation) + p[:, 2] * math.sin(self.elevation)
        u = (WIDTH / 2 + right * self.scale).astype(int)
        v = (HEIGHT / 2 - up * self.scale).astype(int)
        return u, v, nearness


def draw_voxels(view: OrbitView, azimuth: float, centres, drones, max_z, resolution) -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), 245, np.uint8)
    if not len(centres):
        return image
    u, v, nearness = view.project(centres, azimuth)
    order = np.argsort(nearness)
    base = np.array(DRONE_BGR, float)[drones % len(DRONE_BGR)]
    shade = 0.35 + 0.65 * np.clip(centres[:, 2] / max_z, 0, 1)
    colours = base * shade[:, None]
    floor = centres[:, 2] < FLOOR_TOP_M
    colours[floor] = 0.3 * base[floor] + 0.7 * 255
    colours = colours.astype(np.uint8)
    half = max(1, int(round(view.scale * resolution / 2)))
    for du in range(-half, half + 1):
        for dv in range(-half, half + 1):
            uu, vv = u[order] + du, v[order] + dv
            inside = (uu >= 0) & (uu < WIDTH) & (vv >= 0) & (vv < HEIGHT)
            image[vv[inside], uu[inside]] = colours[order][inside]
    return image


def annotate(image, view, azimuth, positions: Dict[int, np.ndarray], names, t_s, voxel_count, title):
    for index, position in positions.items():
        u, v, _ = view.project(position[None, :], azimuth)
        cv2.circle(image, (int(u[0]), int(v[0])), 9, (255, 255, 255), -1)
        cv2.circle(image, (int(u[0]), int(v[0])), 7, DRONE_BGR[index % len(DRONE_BGR)], -1)
        cv2.putText(image, names[index], (int(u[0]) + 10, int(v[0]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (25, 25, 25), 2, cv2.LINE_AA)
    text = "%s   t = %3.0f s   %d voxels" % (title, t_s, voxel_count)
    cv2.putText(image, text, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (25, 25, 25), 2, cv2.LINE_AA)
    return image


@dataclass
class VoxelRun:
    drones: List[DroneFrames]
    t0: float          # first depth frame, the video's zero
    end_s: float
    centres: np.ndarray
    first_s: np.ndarray
    owner: np.ndarray


def build_voxels(run_dir: str, resolution: float, max_z: float) -> VoxelRun:
    forward, max_range = run_settings(run_dir)
    drones = load_drones(run_dir, forward)
    if not drones:
        raise SystemExit("no depth_*/chunk_*.npz in %s; was the run logged with the depth logger?" % run_dir)
    t0 = min(d.t[0] for d in drones)
    events = sorted((t - t0, i, k) for i, d in enumerate(drones) for k, t in enumerate(d.t))
    voxels = VoxelMap(resolution, min_hits=2)
    for t, i, k in events:
        x, y, z, yaw = drones[i].pose[k]
        points = depth_to_world(drones[i].depth[k], BodyPose(x, y, z, yaw), drones[i].camera, max_range)
        voxels.add(points[(points[:, 2] > -0.3) & (points[:, 2] < max_z)], i, t)
    centres, first, owner = voxels.confirmed()
    return VoxelRun(drones, t0, events[-1][0], centres, first, owner)


def render(run_dir: str, resolution: float, max_z: float, frame_period_s: float, title: str,
           elevation_deg: float = ELEVATION_DEG) -> None:
    run = build_voxels(run_dir, resolution, max_z)
    drones, t0, centres, first, owner = run.drones, run.t0, run.centres, run.first_s, run.owner
    view = OrbitView(centres, elevation_deg)
    names = [d.name for d in drones]
    writer = cv2.VideoWriter(os.path.join(run_dir, "voxels.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             PLAYBACK_FPS, (WIDTH, HEIGHT))
    end = run.end_s
    frame_times = np.arange(0.0, end + frame_period_s, frame_period_s)
    for n, t in enumerate(frame_times):
        azimuth = n * ORBIT_RAD_PER_FRAME
        shown = first <= t
        positions = {}
        for i, d in enumerate(drones):
            k = np.searchsorted(d.t - t0, t, side="right") - 1
            if k >= 0:
                positions[i] = d.pose[k, :3]
        image = draw_voxels(view, azimuth, centres[shown], owner[shown], max_z, resolution)
        writer.write(annotate(image, view, azimuth, positions, names, t, int(shown.sum()), title))
    writer.release()   # without this the MP4 has no index and will not play
    final = draw_voxels(view, len(frame_times) * ORBIT_RAD_PER_FRAME, centres, owner, max_z, resolution)
    cv2.imwrite(os.path.join(run_dir, "voxels_final.png"),
                annotate(final, view, len(frame_times) * ORBIT_RAD_PER_FRAME, {}, names, end, len(centres), title))
    print("%s: %d voxels from %d drones, %d frames" % (run_dir, len(centres), len(drones), len(frame_times)))


FOLLOW_FPS = 20
FOLLOW_FRAME_PERIOD_S = 0.5
FOLLOW_HFOV_RAD = math.radians(80)
FOLLOW_BACK_M, FOLLOW_UP_M, FOLLOW_LOOK_AHEAD_M = 6.0, 5.5, 5.0   # above the 2.4 m voxel ceiling: never behind a wall
FOLLOW_RANGE_M = 45.0
FOLLOW_YAW_SMOOTHING = 0.15   # per frame; the logged yaw jitters while the drone corrects


def pose_at(drone: DroneFrames, t: float) -> np.ndarray:
    """x, y, z, yaw interpolated between the logged depth frames (logged about once a second)."""
    times = drone.t - drone.t[0]
    k = int(np.clip(np.searchsorted(times, t) - 1, 0, len(times) - 2))
    a = float(np.clip((t - times[k]) / max(times[k + 1] - times[k], 1e-6), 0.0, 1.0))
    p0, p1 = drone.pose[k], drone.pose[k + 1]
    yaw = p0[3] + a * math.remainder(p1[3] - p0[3], math.tau)
    return np.array([*(p0[:3] + a * (p1[:3] - p0[:3])), yaw])


class ChaseCamera:
    """Pinhole camera behind and above a drone, looking past it along its heading."""

    def __init__(self, drone_xyz: np.ndarray, yaw: float):
        heading = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        self.eye = drone_xyz - FOLLOW_BACK_M * heading + np.array([0.0, 0.0, FOLLOW_UP_M])
        target = drone_xyz + FOLLOW_LOOK_AHEAD_M * heading
        self.forward = (target - self.eye) / np.linalg.norm(target - self.eye)
        self.right = np.cross(self.forward, [0.0, 0.0, 1.0])
        self.right /= np.linalg.norm(self.right)
        self.up = np.cross(self.right, self.forward)
        self.focal = WIDTH / 2 / math.tan(FOLLOW_HFOV_RAD / 2)

    def project(self, points: np.ndarray):
        rel = points - self.eye
        depth = rel @ self.forward
        safe = np.maximum(depth, 1e-3)
        u = WIDTH / 2 + self.focal * (rel @ self.right) / safe
        v = HEIGHT / 2 - self.focal * (rel @ self.up) / safe
        return u.astype(int), v.astype(int), depth


def draw_chase(camera: ChaseCamera, centres, owner, max_z, resolution) -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), 245, np.uint8)
    near = np.linalg.norm(centres[:, :2] - camera.eye[:2], axis=1) < FOLLOW_RANGE_M
    centres, owner = centres[near], owner[near]
    u, v, depth = camera.project(centres)
    visible = (depth > 0.3) & (u > -50) & (u < WIDTH + 50) & (v > -50) & (v < HEIGHT + 50)
    u, v, depth, centres, owner = u[visible], v[visible], depth[visible], centres[visible], owner[visible]
    base = np.array(DRONE_BGR, float)[owner % len(DRONE_BGR)]
    colours = base * (0.35 + 0.65 * np.clip(centres[:, 2] / max_z, 0, 1))[:, None]
    floor = centres[:, 2] < FLOOR_TOP_M
    colours[floor] = 0.3 * base[floor] + 0.7 * 255
    colours = (colours * np.clip(1.15 - depth / FOLLOW_RANGE_M, 0.55, 1.0)[:, None]
               + 245 * (1 - np.clip(1.15 - depth / FOLLOW_RANGE_M, 0.55, 1.0))[:, None]).astype(np.uint8)
    half = np.clip(np.ceil(camera.focal * resolution / depth / 2), 1, 12).astype(int)
    order = np.argsort(-depth)   # painter's order: far first, so nearer voxels cover them
    for band in np.array_split(order, 24):
        for size in np.unique(half[band]):
            pick = band[half[band] == size]
            for du in range(-size, size + 1):
                for dv in range(-size, size + 1):
                    uu, vv = u[pick] + du, v[pick] + dv
                    inside = (uu >= 0) & (uu < WIDTH) & (vv >= 0) & (vv < HEIGHT)
                    image[vv[inside], uu[inside]] = colours[pick][inside]
    return image


def render_follow(run_dir: str, drone_name: str, resolution: float, max_z: float, title: str) -> str:
    run = build_voxels(run_dir, resolution, max_z)
    names = [d.name for d in run.drones]
    if drone_name not in names:
        raise SystemExit("no drone %s in %s (have %s)" % (drone_name, run_dir, ", ".join(names)))
    followed = names.index(drone_name)
    out = os.path.join(run_dir, "voxels_follow_%s.mp4" % drone_name)
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), FOLLOW_FPS, (WIDTH, HEIGHT))
    offset = run.drones[followed].t[0] - run.t0
    yaw = None
    for t in np.arange(0.0, run.end_s, FOLLOW_FRAME_PERIOD_S):
        pose = pose_at(run.drones[followed], t - offset)
        yaw = pose[3] if yaw is None else yaw + FOLLOW_YAW_SMOOTHING * math.remainder(pose[3] - yaw, math.tau)
        camera = ChaseCamera(pose[:3], yaw)
        shown = run.first_s <= t
        image = draw_chase(camera, run.centres[shown], run.owner[shown], max_z, resolution)
        for index, drone in enumerate(run.drones):
            p = pose_at(drone, t - (drone.t[0] - run.t0))[:3]
            u, v, depth = camera.project(p[None, :])
            if depth[0] > 0.3 and 0 <= u[0] < WIDTH and 0 <= v[0] < HEIGHT:
                radius = int(np.clip(camera.focal * 0.25 / depth[0], 4, 18))
                cv2.circle(image, (int(u[0]), int(v[0])), radius + 2, (255, 255, 255), -1)
                cv2.circle(image, (int(u[0]), int(v[0])), radius, DRONE_BGR[index % len(DRONE_BGR)], -1)
                cv2.putText(image, drone.name, (int(u[0]) + radius + 4, int(v[0]) - radius), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (25, 25, 25), 2, cv2.LINE_AA)
        text = "%s   following %s   t = %3.0f s   %d voxels" % (title, drone_name, t, int(shown.sum()))
        cv2.putText(image, text, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (25, 25, 25), 2, cv2.LINE_AA)
        writer.write(image)
    writer.release()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--resolution", type=float, default=0.1)
    parser.add_argument("--max-z", type=float, default=2.4, help="drop voxels above this height (the ceiling)")
    parser.add_argument("--frame-period", type=float, default=2.0, help="mission seconds per video frame")
    parser.add_argument("--title", default="")
    parser.add_argument("--elevation", type=float, default=ELEVATION_DEG, help="view angle above the horizon, degrees")
    parser.add_argument("--follow", metavar="DRONE", help="instead: a chase camera behind DRONE, voxels_follow_DRONE.mp4")
    args = parser.parse_args()
    if args.follow:
        print(render_follow(os.path.abspath(args.run_dir), args.follow, args.resolution, args.max_z, args.title))
    else:
        render(os.path.abspath(args.run_dir), args.resolution, args.max_z, args.frame_period, args.title, args.elevation)


if __name__ == "__main__":
    main()
