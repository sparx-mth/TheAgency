"""One oblique stride on observed floor when a decided STOP cannot advance straight."""
from __future__ import annotations

import math

from sparx_agency.core.common.types import normalize_angle
from sparx_agency.core.planning.exploration.falcon.travel import segment_clear
from sparx_agency.core.planning.objnav.action_converter.action_choice import turn_action
from sparx_agency.core.planning.objnav.action_converter.path_geometry import project_onto_path
from sparx_agency.core.planning.objnav.types.command import NavigationCommand


def _safe_stride(floor, here, yaw, stride, memory, near, min_range, body):
    end = (here[0] + stride * math.cos(yaw), here[1] + stride * math.sin(yaw))
    path = (here, end)
    if (project_onto_path(path, *memory)[2] < min_range or
            project_onto_path(path, *near)[2] < body):
        return None
    grid = floor.world.world_to_grid
    if not segment_clear(floor.standable, grid(*here), grid(*end)):
        return None
    return end


def sidestep_command(closing, obs, stage):
    """Turn on the action lattice, recheck clearance, then attempt at most one stride."""
    a, s, policy = closing.stop_approach, closing.settings, closing.policy
    spec, world = policy.episode.action_spec, policy.last_world
    remaining = min(policy.episode.max_steps - obs.step - 1, s.stop_approach_max_actions - a["actions"])
    if (not a["measured"] or remaining < 1 or a["steps"] >= s.stop_approach_max_steps
            or world is None or policy.mapping.floor_id != closing.floor_id):
        return None
    here = (obs.pose.x, obs.pose.y)
    floor = closing.standing_floor(obs, world)
    memory, near = closing.xyz[:2], a["near_xy"]
    stride, turn = spec.forward_step_m, spec.turn_angle_rad

    def endpoint(yaw):
        return _safe_stride(floor, here, yaw, stride, memory, near,
                            s.stop_approach_min_range_m, policy.settings.body_radius_m)

    if "sidestep" not in a:
        options = []
        for n in range(1, min(remaining - 1, int((math.pi / 2 + 1e-8) / turn)) + 1):
            if n * turn < math.pi / 4:
                continue
            for sign in (1, -1):
                yaw = normalize_angle(obs.pose.yaw + sign * n * turn)
                end = endpoint(yaw)
                if end is not None:
                    options.append((math.dist(end, near), n, -sign, yaw))
        if not options:
            return None
        a["sidestep"] = {"yaw": min(options)[-1], "prior_steps": a["steps"], "refused": False}
    yaw = a["sidestep"]["yaw"]
    turning = turn_action(normalize_angle(yaw - obs.pose.yaw), turn) is not None
    if endpoint(yaw if turning else obs.pose.yaw) is None:
        return None
    info = dict(a["info"], phase="ADVANCE", stop_approach=dict(stage, ended=None),
                reason="one observed-free oblique stride before STOP")
    if turning:
        return NavigationCommand.hold(final_yaw=yaw, info=info)
    aim = (here[0] + 2 * stride * math.cos(obs.pose.yaw), here[1] + 2 * stride * math.sin(obs.pose.yaw))
    return NavigationCommand.follow((here, aim), info=info)
