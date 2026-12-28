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
