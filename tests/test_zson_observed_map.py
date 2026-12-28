import math
from types import SimpleNamespace

import numpy as np

from sparx_agency.core.planning.object_search.world_model.observed_map import ObservedMap
from sparx_agency.core.planning.objnav.types.pose import AgentPose
from sparx_agency.tasks.planning.objnav_benchmark_runtime.gibson.protocol import PROTOCOL


def test_wall_is_mapped_and_remembered_after_turning_around():
    camera = PROTOCOL.camera()
    k = camera.intrinsics
    mapping = ObservedMap(size_m=30, resolution_m=0.1)

    def scan(step, yaw):
        return mapping.update(SimpleNamespace(
            camera=camera, pose=AgentPose(0, 0, 0, yaw), step=step,
            depth_m=np.full((k.height, k.width), 2.05, dtype=np.float32),
        ))

    def cell(world, x):
        gx, gy = world.world_to_grid(x, 0.0)
        return world.grid[gy, gx]

    front = scan(0, 0.0)
    assert cell(front, 1.0) == front.values.free
    assert cell(front, 2.05) == front.values.occupied
    assert cell(front, 3.0) == front.values.unknown
    assert cell(front, -2.05) == front.values.unknown

    back = scan(1, math.pi)
    assert cell(back, -2.05) == back.values.occupied
    assert cell(back, 2.05) == back.values.occupied


def test_repeated_blocked_step_resists_clear_depth_rays():
    camera = PROTOCOL.camera()
    k = camera.intrinsics
    mapping = ObservedMap(size_m=30, resolution_m=0.1)
    obs = SimpleNamespace(
        camera=camera, pose=AgentPose(0, 0, 0, 0), step=0,
        depth_m=np.full((k.height, k.width), 2.05, dtype=np.float32),
    )
    step_m = 0.25
    world = mapping.update(obs)
    x, y = world.world_to_grid(step_m, 0.0)
    agent_x, agent_y = world.world_to_grid(0.0, 0.0)
    assert world.grid[y, x] == world.values.free

    def advance(frames):
        for _ in range(frames):
            obs.step += 1
            result = mapping.update(obs)
        return result

    mapping.notify_blocked(obs, step_m)
    first = advance(1)
    assert first.grid[y, x] == first.values.occupied
    assert first.grid[y + 1, x] != first.values.occupied
    cleared = advance(44)
    assert cleared.grid[y, x] == cleared.values.free

    # Same pose and depth, but a second refusal now protects adjacent cells too.
    mapping.notify_blocked(obs, step_m)
    repeated = advance(45)
    assert np.all(repeated.grid[y - 1:y + 2, x] == repeated.values.occupied)
    assert repeated.grid[agent_y, agent_x] == repeated.values.free

