"""Synthetic control/geometry regressions, not Habitat navigation scores."""
from dataclasses import replace
from types import SimpleNamespace
import math

import numpy as np
import pytest

from sparx_agency.core.planning.environment import OccupancyGrid2D, OccupancyGrid2DParams
from sparx_agency.core.planning.objnav.action_converter.converter import DiscreteActionConverter
from sparx_agency.core.planning.objnav.action_converter.transition import apply_action
from sparx_agency.core.planning.objnav.camera_geometry import project_to_image
from sparx_agency.core.planning.objnav.labels.datasets.gibson import gibson_label_mapper
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction
from sparx_agency.core.planning.objnav.types.pose import AgentPose
from sparx_agency.tasks.mapping.scene_graph.serve.contract import DetectionWire
from sparx_agency.tasks.planning.objnav_benchmark_runtime.gibson.multifloor_dataset import MULTIFLOOR_PROTOCOL
from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.simulator import HabitatRGBDSimulator
from sparx_agency.core.planning.object_search.closing.stop_criterion import EUCLIDEAN, PLANAR
from sparx_agency.core.planning.object_search.closing.target_closing import TargetClosingSettings
from sparx_agency.core.planning.object_search.world_model.standing_floor import standing_floor as strict_standing_floor
from sparx_agency.tasks.planning.objnav_benchmark_runtime.tests.test_method import setup_policy, observation


def floored(obs):
    """``obs`` with the floor in front of its flat depth: a row whose ray meets the floor first reads the floor.

    A flat depth alone is a wall reaching below the floor with nothing between -- a pit in front of the object,
    and since 2026-10-31 the guard measures drops along those rays (``multifloor/drop_rays``).
    """
    k, depth = obs.camera.intrinsics, obs.depth_m.copy()
    for v in range(k.height):
        dz = (v - k.cy) / k.fy
        if dz > 1e-3:
            depth[v, :] = np.minimum(depth[v, :], obs.camera.height_m / dz)
    return replace(obs, depth_m=depth)


def forbidden(*args, **kwargs):
    raise AssertionError("Global exploration was called after target takeover")


def walled_off(x0=0.5, x1=0.7):
    """Known floor everywhere, and a wall the whole height of the map between the agent (x = 0) and what lies ahead.

    The map's own way of saying there is nowhere to stand near the target: nothing beyond the wall is joined to
    the agent, and the floor on its own side ends too near for a walk toward the target to be worth taking
    (``nearest_progress_m``). Until 2026-11-15 these fixtures said it with a navmesh projector that refused every
    point; the agent has no such oracle any more, only its map.
    """
    data = np.zeros((200, 200), np.int8)
    params = OccupancyGrid2DParams(.1, -10, -10)
    grid = OccupancyGrid2D(data, params)
    gx0, _ = grid.world_to_grid(x0, 0.0)
    gx1, _ = grid.world_to_grid(x1, 0.0)
    data[:, gx0:gx1 + 1] = grid.values.occupied
    return OccupancyGrid2D(data, params)


def freeze_global(monkeypatch, policy):
    for owner, names in ((policy, ("_decide", "_refresh_graph")),
                         (policy.loop, ("plan", "charge")), (policy.fallback, ("plan",)),
                         (policy.graph, ("reason",)), (policy.llm_client, ("chat_json",)),
                         (policy.building, ("plan", "prepare_observation", "observe", "filter_action"))):
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)


@pytest.mark.parametrize("explorer", ["frontier", "falcon"])
def test_two_frames_take_over_both_explorers_without_global_calls(monkeypatch, explorer):
    p, ep = setup_policy(duplicate=True, local_exploration=explorer)
    freeze_global(monkeypatch, p)
    first = p.plan(observation(ep, 0))
    assert p.closing.active and not p.closing.locked and not first.stop
    assert p.plan(observation(ep, 0)) is first
    assert p.closing.count == 1
    command = p.plan(observation(ep, 1))
    assert command.stop and p.closing.locked
    assert p.filter_action(observation(ep, 1), DiscreteAction.STOP) == DiscreteAction.STOP
    p.notify_action(observation(ep, 1), DiscreteAction.STOP)
    assert p.graph.queries == p.solver.calls == 0
    assert p.episode_info()["target_closing"]["locked"]
    p.reset(ep, p.target)
    assert not p.closing.active


def test_confidence_threshold_does_not_enter_legacy_pursuit():
    p, ep = setup_policy()
    p.detector.detect = lambda rgb: [DetectionWire("chair", .49, (280, 200, 360, 280))]
    assert not p.plan(observation(ep, 0, depth=3)).stop
    assert not p.closing.active and p._target_xy is None


@pytest.mark.parametrize("depth", [float("nan"), float("inf"), 0.0])
def test_invalid_depth_never_locks_but_begins_a_bearing_approach(depth):
    """A confident box without depth support has nothing a second frame can be checked against: it never
    locks. Since 2026-10-21 it does suspend exploration -- for a bounded walk along the box's bearing
    (``bearing_start``), begun once the class has been in the frame on two consecutive actions, until a
    frame has the depth; with the knob off, exploration keeps ownership as before."""
    p, ep = setup_policy()
    first = p.plan(observation(ep, 0, depth=depth))
    assert not first.stop and not p.closing.active, "one frame of a far box is a flicker: no walk yet"
    for step in range(1, 4):
        command = p.plan(observation(ep, step, depth=depth))
        assert not command.stop and p.closing.active and not p.closing.locked
        assert p.closing.phase == "BEARING" and p.closing.count == 0 and p.closing.xyz is None
        assert command.info["kind"] == "target_closing" and command.info["phase"] == "target_bearing"
        assert command.info["target_visible"] and not command.info["target_measured"]
    assert p.closing.bearing_starts == 1 and p.closing.releases == 0 and p._target_xy is None
    off, ep_off = setup_policy(target_closing={"bearing_start": False})
    for step in range(3):
        command = off.plan(observation(ep_off, step, depth=depth))
        assert not command.stop and not off.closing.active and off.closing.phase == "SEARCH"
    assert off.closing.bearing_starts == 0


def test_the_bearing_approach_faces_the_box_then_steps_and_a_frame_with_depth_starts_the_verification(monkeypatch):
    """The chair box sits right of the frame centre: the first bearing action turns toward it, the next
    ones step; when depth arrives the ordinary verification begins on THAT frame with its own clock, and
    the lock follows on the next consecutive frame as it always did."""
    p, ep = setup_policy()
    p.detector.detect = lambda rgb: [DetectionWire("chair", 0.9, (520, 200, 600, 280))]     # more than a turn right of centre
    p.plan(observation(ep, 0, depth=float("nan")))
    command = p.plan(observation(ep, 1, depth=float("nan")))
    assert p.closing.active and p.closing.phase == "BEARING"
    assert not command.waypoints and command.final_yaw is not None, "face the detection first"
    assert command.info["bearing_step"] == "face the detection" and command.final_yaw < 0, "the box is right of centre"
    p.detector.detect = lambda rgb: [DetectionWire("chair", 0.9, (280, 200, 360, 280))]     # centred once turned
    faced = replace(observation(ep, 2, depth=float("nan")), pose=AgentPose(0.0, 0.0, 0.0, float(command.final_yaw)))
    stepped = p.plan(faced)
    assert stepped.waypoints and stepped.info["bearing_step"] == "toward the detection"
    assert p.closing.bearing["actions"] == 2 and p.closing.bearing["last_seen"] == 2
    # Depth from closer: the verification starts here, the bearing walk's actions are not its clock's.
    p.plan(observation(ep, 3, depth=2.0))
    assert p.closing.active and p.closing.phase == "VERIFY" and p.closing.bearing is None
    assert p.closing.started == 3 and p.closing.count == 1 and not p.closing.locked
    assert p.closing.bearing_resolved == 1 and p.closing.bearing_abandoned == 0
    freeze_global(monkeypatch, p)
    p.plan(observation(ep, 4, depth=2.0))
    assert p.closing.locked and p.closing.count == 2


def test_a_strong_box_cut_by_the_frames_edge_begins_a_bearing_re_look_that_faces_it_and_levels_the_camera(monkeypatch):
    """00880-Nfvxx8J5NCo/000009 (2026-11-05), actions 327-337: the television in ten consecutive frames, cut by the
    top edge under the doorway look-down's 30-degree pitch and then by the left edge as the agent walked past,
    every frame border-rejected and dropped without a word. A strong sliver is a sighting: the bearing approach
    faces it (and levels the camera when the top edge cut it), and the whole box of the next frame is judged
    as any other -- here it projects, and the verification starts."""
    # Left edge, level camera (the Gibson spec: no tilt): the first bearing action turns left toward the box.
    p, ep = setup_policy()
    p.detector.detect = lambda rgb: [DetectionWire("chair", 1.0, (0, 136, 56, 248))]       # 56 x 112 px at x = 0
    first = p.plan(observation(ep, 0, depth=2.0))
    assert not p.closing.active and p.closing.border_rejections == 1, "one frame of a sliver: a flicker still"
    command = p.plan(observation(ep, 1, depth=2.0))
    assert p.closing.active and p.closing.phase == "BEARING" and p.closing.bearing_clipped_starts == 1
    assert command.final_yaw is not None and command.final_yaw > 0, "the box is at the left edge: turn left"
    assert command.info["bearing_clipped"] == ["left"] and "cut by the frame's left edge" in command.info["reason"]
    assert p.closing.border_rejections == 2 and p.closing.count == 0 and p.closing.xyz is None
    # Turned: the box is whole, it has depth, the ordinary verification begins on this frame.
    p.detector.detect = lambda rgb: [DetectionWire("chair", 1.0, (280, 136, 340, 248))]
    faced = replace(observation(ep, 2, depth=2.0), pose=AgentPose(0.0, 0.0, 0.0, float(command.final_yaw)))
    p.plan(faced)
    assert p.closing.phase == "VERIFY" and p.closing.bearing is None and p.closing.bearing_resolved == 1
    # Top edge under a pitched-down camera (the look-down): the camera is levelled first, then the turn.
    q, original = setup_policy()
    ep2 = tilt_episode(q, original)
    pitched = math.radians(30.0)
    q.detector.detect = lambda rgb: [DetectionWire("chair", 1.0, (211, 0, 312, 22))]      # 101 x 22 px at y = 0
    q.plan(replace(observation(ep2, 0, depth=2.0), pose=AgentPose(0, 0, 0, 0, camera_pitch=pitched)))
    command = q.plan(replace(observation(ep2, 1, depth=2.0), pose=AgentPose(0, 0, 0, 0, camera_pitch=pitched)))
    assert q.closing.active and q.closing.phase == "BEARING" and q.closing.bearing["clipped"] == ["top"]
    assert command.info["bearing_step"] == "tilt the camera toward the cut edge"
    assert command.camera_pitch is not None and abs(command.camera_pitch) < 1e-6, "the level view"
    # Levelled: the box stands whole in the frame and projects; the verification begins.
    q.detector.detect = lambda rgb: [DetectionWire("chair", 1.0, (280, 136, 340, 248))]
    q.plan(replace(observation(ep2, 2, depth=2.0), pose=AgentPose(0, 0, 0, 0, camera_pitch=0.0)))
    assert q.closing.phase == "VERIFY" and q.closing.bearing_resolved == 1
    # Off: the sliver is dropped as before.
    r, ep3 = setup_policy(target_closing={"bearing_clipped": False})
    r.detector.detect = lambda rgb: [DetectionWire("chair", 1.0, (0, 136, 56, 248))]
    for step in range(3):
        r.plan(observation(ep3, step, depth=2.0))
    assert not r.closing.active and r.closing.bearing_clipped_starts == 0 and r.closing.border_rejections == 3
    with pytest.raises(ValueError):
        TargetClosingSettings(bearing_clipped="yes")


def test_a_bearing_approach_is_given_up_when_the_box_is_lost_or_the_actions_run_out_and_not_retried_from_the_spot():
    p, ep = setup_policy()
    p.plan(observation(ep, 0, depth=float("nan")))
    p.plan(observation(ep, 1, depth=float("nan")))
    assert p.closing.active and p.closing.phase == "BEARING"
    seen = p.detector.detect
    p.detector.detect = lambda rgb: []                                 # the class drops out of the frame
    for step in range(2, 2 + p.settings.target_closing.bearing_lost_frames):
        p.plan(observation(ep, step, depth=float("nan")))
    assert not p.closing.active and p.closing.phase == "SEARCH" and p.closing.bearing is None
    assert p.closing.bearing_abandoned == 1 and p.closing.last_release.startswith("bearing approach given up: lost")
    assert p.closing.rejected == [] and p.closing.releases == 0, "nothing was placed: no rejection memory"
    # Seen again from the same spot: refused; from well away: walked after again, within its bound.
    p.detector.detect = seen
    for step in range(10, 13):
        p.plan(observation(ep, step, depth=float("nan")))
    assert not p.closing.active and p.closing.bearing_refusals >= 1 and p.closing.bearing_starts == 1
    far = AgentPose(3.0, 0.0, 0.0, 0.0)
    for step in range(20, 22):
        p.plan(replace(observation(ep, step, depth=float("nan")), pose=far))
    assert p.closing.active and p.closing.bearing_starts == 2
    yaw = 0.0
    for step in range(22, 22 + p.settings.target_closing.bearing_max_actions + 2):
        pose = AgentPose(3.0 + 0.1 * (step - 22), 0.0, 0.0, yaw)   # the agent moves, the box never gets depth
        command = p.plan(replace(observation(ep, step, depth=float("nan")), pose=pose))
        if command.final_yaw is not None and not command.waypoints:
            yaw = float(command.final_yaw)
        if not p.closing.active:
            break
    assert not p.closing.active and p.closing.bearing_abandoned == 2
    assert p.closing.last_release.startswith("bearing approach given up: out of actions")


def test_a_bearing_approach_ends_after_its_walk_or_when_the_box_is_near_and_still_depthless():
    """Corozal/000001 (2026-10-21): a television first seen at ~5.5 m was walked toward for 3.75 m and never
    projected (a screen is a hole in the mesh); the walk left the agent beside another television."""
    p, ep = setup_policy()
    p.plan(observation(ep, 0, depth=float("nan")))
    command = p.plan(observation(ep, 1, depth=float("nan")))
    assert p.closing.active and p.closing.phase == "BEARING"
    far = AgentPose(3.2, 0.0, 0.0, 0.0)                               # three metres on, the box still depthless
    p.plan(replace(observation(ep, 2, depth=float("nan")), pose=far))
    assert not p.closing.active and p.closing.last_release.startswith("bearing approach given up: walked")
    # Near and unmeasurable: a box a third of the frame tall without depth ends the walk, and nothing STOPs on it.
    p2, ep2 = setup_policy()
    p2.plan(observation(ep2, 0, depth=float("nan")))
    p2.plan(observation(ep2, 1, depth=float("nan")))
    assert p2.closing.active
    p2.detector.detect = lambda rgb: [DetectionWire("chair", 0.9, (240, 120, 400, 300))]   # 180 of 480 rows
    command = p2.plan(observation(ep2, 2, depth=float("nan")))
    assert not p2.closing.active and not command.stop
    assert p2.closing.last_release.startswith("bearing approach given up: near and unmeasurable")
    with pytest.raises(ValueError):
        TargetClosingSettings(bearing_max_walk_m=0.0)
    with pytest.raises(ValueError):
        TargetClosingSettings(bearing_near_box_frac=1.5)


def test_a_bearing_approach_that_goes_nowhere_is_given_up():
    p, ep = setup_policy()
    p.plan(observation(ep, 0, depth=float("nan")))
    command = p.plan(observation(ep, 1, depth=float("nan")))
    yaw = float(command.final_yaw) if command.final_yaw is not None else 0.0
    for step in range(2, 12):                                          # faced, stepping, and the pose never changes
        command = p.plan(replace(observation(ep, step, depth=float("nan")), pose=AgentPose(0.0, 0.0, 0.0, yaw)))
        if not p.closing.active:
            break
        if command.final_yaw is not None and not command.waypoints:
            yaw = float(command.final_yaw)
    assert not p.closing.active and p.closing.last_release.startswith("bearing approach given up: not moving")
    assert p.closing.bearing_abandoned == 1 and len(p.closing.bearing_failures) == 1


def test_depth_arrives_later_and_only_then_takes_over(monkeypatch):
    """Exploration keeps ownership through depthless frames; the first projected
    frame starts the takeover and the second consecutive one locks it."""
    p, ep = setup_policy()
    assert not p.plan(observation(ep, 0, depth=float("nan"))).stop and not p.closing.active
    p.plan(observation(ep, 1, depth=2))
    assert p.closing.active and p.closing.count == 1 and not p.closing.locked
    freeze_global(monkeypatch, p)
    p.plan(observation(ep, 2, depth=2))
    assert p.closing.locked and p.closing.count == 2


# -- detect high, associate low (Ranchester 2026-10-04: 0.68 at one heading, 0.42 centred) ----
def test_a_weak_resighting_on_the_anchor_completes_the_lock(monkeypatch):
    p, ep = setup_policy()
    p.detector.detect = lambda rgb: [DetectionWire("chair", .68, (280, 200, 360, 280))]
    p.plan(observation(ep, 0, depth=3.8))
    assert p.closing.active and p.closing.count == 1 and not p.closing.locked
    freeze_global(monkeypatch, p)
    p.detector.detect = lambda rgb: [DetectionWire("chair", .42, (280, 200, 360, 280))]   # same object, under 0.50
    p.plan(observation(ep, 1, depth=3.8))
    assert p.closing.locked and p.closing.count == 2
    assert p.closing.weak_resightings == 1
    assert p.episode_info()["target_closing"]["weak_resightings"] == 1


def test_a_weak_box_elsewhere_is_not_a_resighting_and_resets_the_run():
    p, ep = setup_policy()
    p.detector.detect = lambda rgb: [DetectionWire("chair", .68, (280, 200, 360, 280))]
    p.plan(observation(ep, 0, depth=3))
    assert p.closing.active and p.closing.count == 1
    p.detector.detect = lambda rgb: [DetectionWire("chair", .42, (40, 200, 120, 280))]     # 1.7 m to the side
    p.plan(observation(ep, 1, depth=3))
    assert p.closing.active and not p.closing.locked and p.closing.count == 0
    assert p.closing.weak_resightings == 0


def test_a_weak_box_never_starts_a_takeover():
    p, ep = setup_policy()
    p.detector.detect = lambda rgb: [DetectionWire("chair", .42, (280, 200, 360, 280))]
    for step in range(3):
        p.plan(observation(ep, step, depth=3))
        assert not p.closing.active and p.closing.count == 0
    assert p._target_xy is None


@pytest.mark.parametrize("kwargs", [{"track_confidence": 0.0}, {"track_confidence": 0.6},
                                    {"track_confidence": float("nan")}, {"track_confidence": True}])
def test_track_confidence_is_validated(kwargs):
    with pytest.raises(ValueError, match="track_confidence"):
        TargetClosingSettings(**kwargs)


def test_nonconsecutive_and_different_objects_do_not_confirm(monkeypatch):
    p, ep = setup_policy()
    freeze_global(monkeypatch, p)
    p.plan(observation(ep, 0, depth=2))
    p.plan(observation(ep, 1, depth=4))
    assert not p.closing.locked
    p.plan(observation(ep, 2, depth=2))
    assert p.closing.count == 1 and not p.closing.locked
    p.plan(observation(ep, 3, depth=2))
    assert p.closing.locked


def test_occlusion_retains_goal_and_same_path_beyond_old_loss_timeout(monkeypatch):
    p, ep = setup_policy(target_closing={"max_reacquire_steps": 2})
    freeze_global(monkeypatch, p)
    world = OccupancyGrid2D(np.zeros((200, 200), np.int8), OccupancyGrid2DParams(.1, -10, -10))
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    p.plan(observation(ep, 0, depth=2))
    initial = p.plan(observation(ep, 1, depth=2))
    goal, xyz = p.closing.path.goal_xyz, p.closing.xyz
    plans = p._plan_calls
    p.detector.detect = lambda rgb: []
    for step in range(2, 12):
        command = p.plan(observation(ep, step, depth=2))
        assert not command.stop and command.waypoints == initial.waypoints and command.waypoints
        assert p.closing.xyz == xyz and p.closing.path.goal_xyz == goal
        assert p.closing.locked and p.closing.phase == "CLOSE_OCCLUDED"
    assert p._plan_calls == plans


def test_terminal_loss_does_not_move_or_stop_on_stale_evidence(monkeypatch):
    p, ep = setup_policy(target_closing={"max_reacquire_steps": 2})
    freeze_global(monkeypatch, p)
    p.plan(observation(ep, 0, depth=2))
    p.plan(observation(ep, 1, depth=2))
    p.detector.detect = lambda rgb: []
    near = replace(observation(ep, 2), pose=AgentPose(1.1, 0, 0, 0))
    for step in (2, 3):
        command = p.plan(replace(near, step=step))
        assert not command.stop and not command.waypoints
    command = p.plan(replace(near, step=4))
    assert not command.stop, "never a STOP on remembered range alone"
    assert not p.closing.locked and p.closing.phase == "RELEASED", "... and the lost lock is given back, the spot remembered"
    p, ep = setup_policy(target_closing={"max_reacquire_steps": 2, "release_on_failed_inspection": False})
    freeze_global(monkeypatch, p)
    p.plan(observation(ep, 0, depth=2))
    p.plan(observation(ep, 1, depth=2))
    p.detector.detect = lambda rgb: []
    for step in (2, 3):
        p.plan(replace(near, step=step))
    with pytest.raises(RuntimeError, match="terminal visual confirmation"):
        p.plan(replace(near, step=4))
    assert p.closing.locked and p.closing.phase == "FAILED"


def test_reobservation_refines_goal_but_missing_frames_do_not(monkeypatch):
    p, ep = setup_policy()
    freeze_global(monkeypatch, p)
    world = OccupancyGrid2D(np.zeros((200, 200), np.int8), OccupancyGrid2DParams(.1, -10, -10))
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    p.plan(observation(ep, 0, depth=3))
    p.plan(observation(ep, 1, depth=3))
    goal = p.closing.path.goal_xyz
    p.plan(observation(ep, 2, depth=3.1))  # small update, keep stable endpoint
    assert p.closing.path.goal_xyz == goal
    # Precision-weighted fusion (since 2026-10-08): the three frames already in the memory
    # outweigh one, so a 0.4 m jump moves the estimate ~0.11 m; 0.7 m is a meaningful one.
    p.plan(observation(ep, 3, depth=3.7))  # still associated, meaningful refinement
    memory = p.closing.memory
    assert memory.n == 4 and memory.anchor[0] == pytest.approx(3.0, abs=0.05)
    assert 3.1 < memory.xyz[0] < 3.3 and memory.sigma_m < 0.07 and memory.spread_m > 0.2
    # A refinement that leaves the standoff inside the terminal radius KEEPS it (since 2026-10-11:
    # Collierville/000194 traded a reachable goal for a ring with no path): counted, re-referenced, same goal.
    assert p.closing.path.refinements == 1 and p.closing.path.kept == 1
    assert p.closing.path.goal_xyz == goal and math.dist(goal[:2], memory.xyz[:2]) <= p.settings.target_closing.terminal_distance_m
    # Two more far frames carry the memory beyond a metre from that goal: the first (3.32 m) is still
    # inside and kept again; the second (3.43 m) puts the goal 1.08 m out -- stale -- and it is re-selected
    # the action it falls out, although the memory moved under the refine distance since the last reference.
    p.plan(observation(ep, 4, depth=4.3))
    assert p.closing.path.goal_xyz == goal and p.closing.path.refinements == 2 and p.closing.path.kept == 2
    p.plan(observation(ep, 5, depth=4.3))
    assert math.dist(goal[:2], p.closing.memory.xyz[:2]) > p.settings.target_closing.terminal_distance_m
    assert p.closing.path.goal_xyz != goal and p.closing.path.refinements == 3 and p.closing.path.kept == 2
    assert p.closing.diagnostics()["goal_kept"] == 2


def test_expected_closing_failure_is_recordable_not_infrastructure():
    from sparx_agency.tasks.planning.objnav_benchmark.agent_contract import decide
    p, ep = setup_policy()
    agent = SimpleNamespace(act=lambda obs: p.closing.fail("terminal visual confirmation unavailable"))
    action, error = decide(agent, observation(ep, 0), ep.action_spec, "record")
    assert action == DiscreteAction.STOP and "terminal visual confirmation" in error
    assert p.closing.phase == "FAILED"  # forced STOP is not target-confirmed success


def test_planner_exception_does_not_reach_exploration_fallback(monkeypatch):
    p, ep = setup_policy()
    freeze_global(monkeypatch, p)
    p.plan(observation(ep, 0, depth=3))
    monkeypatch.setitem(p.__dict__, "_plan_to", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("planner broken")))
    with pytest.raises(RuntimeError, match="planner broken"):
        p.plan(observation(ep, 1, depth=3))
    assert p.closing.active and p.closing.locked


def test_a_ring_point_with_no_standing_floor_near_it_is_never_planned_to(monkeypatch):
    """The floor round the target has never been observed: no ring point has standing floor within reach, so the
    raw ring point is not handed to the planner (which would snap it wherever it liked) -- the planner is not
    asked at all. Until 2026-11-15 it took the simulator's navmesh refusing the point to say this."""
    p, ep = setup_policy()
    freeze_global(monkeypatch, p)
    data = np.full((200, 200), -1, np.int8)                 # unobserved everywhere ...
    world = OccupancyGrid2D(data, OccupancyGrid2DParams(.1, -10, -10))
    gx, gy = world.world_to_grid(0.0, 0.0)
    data[gy - 4:gy + 5, gx - 4:gx + 5] = world.values.free  # ... but the patch the agent stands on
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    monkeypatch.setitem(p.__dict__, "_plan_to", forbidden)
    p.plan(observation(ep, 0, depth=3))
    command = p.plan(observation(ep, 1, depth=3))
    assert not command.stop and not command.waypoints and p.closing.locked
    assert p.closing.path.goal_xyz is None and p.closing.no_path_steps == 1
    assert not hasattr(p, "target_projector") and not hasattr(p, "optimistic_planner")
    assert "target_navmesh_projection" not in p.configuration() and "observed map only" in p.configuration()["standing_points"]


@pytest.mark.parametrize("column, expected", [(100, DiscreteAction.TURN_LEFT), (540, DiscreteAction.TURN_RIGHT)])
def test_bbox_yaw_sign_and_offcenter_stop_rejection(column, expected):
    p, ep = setup_policy()
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (column-30, 200, column+30, 280))]
    p.plan(observation(ep, 0, depth=.6))
    command = p.plan(observation(ep, 1, depth=.6))
    assert not command.stop
    assert DiscreteActionConverter(ep.action_spec).step(AgentPose(0, 0, 0, 0), command).action == expected


@pytest.mark.parametrize("occlusion", [False, True])
def test_actual_converter_closes_low_target_looks_down_and_stops(monkeypatch, occlusion):
    p, original = setup_policy(target_closing={"max_reacquire_steps": 2})
    ep = replace(original, target_category="toilet", action_spec=MULTIFLOOR_PROTOCOL.actions())
    p.reset(ep, gibson_label_mapper().target_labels("toilet"))
    freeze_global(monkeypatch, p)
    world = OccupancyGrid2D(np.zeros((200, 200), np.int8), OccupancyGrid2DParams(.1, -10, -10))
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    target = np.array([[2.0, 0.0, .45]])
    converter, pose, actions = DiscreteActionConverter(ep.action_spec), AgentPose(0, 0, 0, 0), []
    standoffs = set()
    for step in range(40):
        pixels, depths = project_to_image(target, ep.camera, pose)
        u, v = pixels[0]
        visible = depths[0] > 0 and 22 < u < 618 and 22 < v < 458
        boxes = [DetectionWire("toilet", .9, (u-20, v-20, u+20, v+20))] if visible and not (occlusion and 2 <= step <= 5) else []
        p.detector.detect = lambda rgb: boxes
        obs = replace(observation(ep, step, depth=float(depths[0])), pose=pose, target_category="toilet")
        command = p.plan(obs)
        if p.closing.path.goal_xyz is not None:
            standoffs.add(tuple(p.closing.path.goal_xyz[:2]))
        action = converter.step(pose, command).action
        assert action is not None
        actions.append(action)
        p.notify_action(obs, action)
        if action == DiscreteAction.STOP:
            assert math.dist((pose.x, pose.y), target[0, :2]) <= p.settings.target_closing.terminal_distance_m
            assert visible and p.closing.locked
            break
        pose = apply_action(pose, action, ep.action_spec)
    assert actions[-1] == DiscreteAction.STOP
    assert DiscreteAction.MOVE_FORWARD in actions and DiscreteAction.LOOK_DOWN in actions
    assert standoffs and p.graph.queries == 0
    for spot in standoffs:                                  # a cell of the agent's own map, at its centre
        assert spot == pytest.approx(world.grid_to_world(*world.world_to_grid(*spot))) and world.is_free(*world.world_to_grid(*spot))
    if occlusion:
        assert p.closing.occluded_path_steps >= 3, "the four hidden frames land in transit (one is spent reaching terminal range)"


def test_bbox_servo_does_not_interrupt_astar_corner_heading(monkeypatch):
    from sparx_agency.core.planning.objnav.types.command import NavigationCommand
    p, ep = setup_policy()
    p.plan(observation(ep, 0, depth=3))
    p.plan(observation(ep, 1, depth=3))
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (60, 200, 140, 280))]
    # Even if the live box asks left, a safe planned detour may need right.
    route = NavigationCommand.follow([(0, 0), (0, -1), (2, -1), (2, 0)])
    monkeypatch.setitem(p.closing.path.__dict__, "command", lambda *args: route)
    obs = replace(observation(ep, 2, depth=2.6), pose=AgentPose(0, 0, 0, -math.pi / 6))
    command = p.plan(obs)
    assert p.closing.last_seen == 2
    assert command.waypoints == route.waypoints and command.final_yaw is None
    assert DiscreteActionConverter(ep.action_spec).step(obs.pose, command).action == DiscreteAction.TURN_RIGHT


def test_the_simulator_bridge_offers_no_navmesh_projection_for_a_standing_point():
    """Until 2026-11-15 ``project_target`` snapped the closing's standoffs onto the navmesh; the agent reads its own map now."""
    sim = HabitatRGBDSimulator(None, None, .18, True, height_m=.88)
    assert not hasattr(sim, "project_target") and not hasattr(sim, "scene_structure")
    p, _ = setup_policy()
    assert not hasattr(p, "target_projector") and "target_navmesh_projection" not in p.configuration()
    assert "observed map" in p.configuration()["standing_points"]


@pytest.mark.parametrize("kwargs", [{"confirmation_frames": 1}, {"confirmation_frames": True},
                                    {"confidence": float("nan")}, {"confidence": 0}, {"max_verify_steps": 0},
                                    {"border_margin_px": -1}, {"border_margin_px": 2.0},
                                    {"release_unverified": 1}, {"rejection_radius_m": 0}])
def test_invalid_closing_settings(kwargs):
    with pytest.raises(ValueError):
        TargetClosingSettings(**kwargs)


@pytest.mark.parametrize("box", [(0, 269, 84, 479), (300, 0, 360, 80), (560, 200, 640, 280), (300, 440, 340, 480)])
def test_border_clipped_box_does_not_start_takeover(box):
    """The Ranchester sofa: an 84 px sliver on the left/bottom edge of a bed. No verification and no lock start on
    it; since 2026-11-05 the second consecutive frame of the sliver begins the bearing RE-LOOK (``bearing_clipped``)
    -- the agent faces the cut edge for a whole view -- which is still no takeover: nothing is placed or counted."""
    p, ep = setup_policy()
    p.detector.detect = lambda rgb: [DetectionWire("chair", .87, box)]
    p.plan(observation(ep, 0, depth=3))
    assert not p.closing.active and p.closing.border_rejections >= 1
    command = p.plan(observation(ep, 1, depth=3))
    assert command is not None and not p.closing.locked and p.closing.count == 0 and p.closing.xyz is None
    assert p.closing.phase == "BEARING" and p.closing.bearing_clipped_starts == 1, "the re-look, not a takeover"
    off, ep_off = setup_policy(target_closing={"bearing_clipped": False})
    off.detector.detect = lambda rgb: [DetectionWire("chair", .87, box)]
    off.plan(observation(ep_off, 0, depth=3))
    assert off.plan(observation(ep_off, 1, depth=3)) is not None and not off.closing.active


def test_locked_target_tolerates_border_spill(monkeypatch):
    p, ep = setup_policy()
    freeze_global(monkeypatch, p)
    world = OccupancyGrid2D(np.zeros((200, 200), np.int8), OccupancyGrid2DParams(.1, -10, -10))
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    p.plan(observation(ep, 0, depth=2))
    p.plan(observation(ep, 1, depth=2))
    assert p.closing.locked
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (260, 120, 380, 480))]
    p.plan(observation(ep, 2, depth=2))
    assert p.closing.last_seen == 2 and p.closing.phase == "CLOSE"


def test_unverified_candidate_releases_to_exploration_and_is_not_retried():
    p, ep = setup_policy(target_closing={"max_verify_steps": 3})
    calls = []
    original = p.loop.plan
    p.loop.plan = lambda *a, **kw: calls.append(a[0].step) or original(*a, **kw)
    p.plan(observation(ep, 0, depth=3))
    assert p.closing.active and not p.closing.locked
    anchor = p.closing.anchor
    p.detector.detect = lambda rgb: []
    for step in (1, 2):
        command = p.plan(observation(ep, step, depth=3))
        assert p.closing.active and not command.stop
    assert calls == [0] or calls == []  # takeover owned steps 0-2
    released_at = len(calls)
    command = p.plan(observation(ep, 3, depth=3))
    assert not p.closing.active and p.closing.phase == "RELEASED" and p.closing.releases == 1
    assert p._target_xy is None and not command.stop
    assert command.info.get("kind") != "target_closing"
    assert len(calls) > released_at  # global exploration resumed on the release step
    assert p.episode_info()["target_closing"]["rejected"][0]["xyz"] == list(anchor)
    # The same spot flickering again (under the override confidence) must not start a second takeover...
    p.detector.detect = lambda rgb: [DetectionWire("chair", .7, (280, 200, 360, 280))]
    p.plan(observation(ep, 4, depth=3))
    assert not p.closing.active
    # ...but a confident, depth-projected object elsewhere still does (1.5 m away
    # from the rejected spot, and close enough to be exempt from the cooldown).
    p.plan(observation(ep, 5, depth=1.5))
    assert p.closing.active
    # A box the depth sensor cannot place never starts one at all.
    p.closing._release(observation(ep, 5, depth=1.5))
    p.plan(observation(ep, 6, depth=6))
    assert not p.closing.active


def test_release_disabled_keeps_episode_ending_error(monkeypatch):
    p, ep = setup_policy(target_closing={"max_verify_steps": 2, "release_unverified": False})
    freeze_global(monkeypatch, p)
    p.plan(observation(ep, 0, depth=3))
    p.detector.detect = lambda rgb: []
    p.plan(observation(ep, 1, depth=3))
    with pytest.raises(RuntimeError, match="consecutive depth-consistent"):
        p.plan(observation(ep, 2, depth=3))
    assert p.closing.phase == "FAILED"


def test_a_target_box_at_a_confirmed_other_objects_spot_is_its_own_instance_and_may_start_a_takeover():
    """Five frames of a bed, then a box that says chair at the same spot. Until 2026-10-07 the chair box
    voted on the bed and lost (``map_rejections``); with classes never merging it is a second instance --
    the detector's word, verified by the takeover's own two frames like any other candidate."""
    p, ep = setup_policy()
    p.detector.detect = lambda rgb: [DetectionWire("bed", .9, (280, 200, 360, 280))]
    for step in range(5):
        p.plan(observation(ep, step, depth=3))
    [bed] = p.landmarks.confirmed()
    assert bed.class_name == "bed" and bed.count == 5 and bed.votes == {}, "no votes without class voting"
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (280, 200, 360, 280))]
    p.plan(observation(ep, 5, depth=3))
    assert p.closing.active and p.closing.map_rejections == 0
    assert sorted(lm.class_name for lm in p.landmarks.all_landmarks()) == ["bed", "chair"], "two instances at one spot"
    assert p.landmarks.confirmed() == [bed], "one chair frame confirms nothing yet"
    assert p.perception.counts.get("outvoted_detections", 0) == 0


# -- the terminal inspection on a big object at close range (Ranchester couch, 2026-10-04) ----
def locked_at_two_metres(monkeypatch, **closing):
    """A chair locked two metres ahead on an empty map; the agent then stands 1.1 m from it."""
    p, ep = setup_policy(target_closing=closing) if closing else setup_policy()
    freeze_global(monkeypatch, p)
    world = OccupancyGrid2D(np.zeros((200, 200), np.int8), OccupancyGrid2DParams(.1, -10, -10))
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    p.plan(observation(ep, 0, depth=2))
    p.plan(observation(ep, 1, depth=2))
    assert p.closing.locked and abs(p.closing.xyz[0] - 2.0) < 0.1 and abs(p.closing.xyz[1]) < 0.1
    # The depth-plane fake reads the chair's lowest point at its seat; a chair stands on the floor (the lock
    # only ever lowers it).
    p.closing.lowest_m = 0.0
    near = replace(observation(ep, 2, depth=0.9), pose=AgentPose(1.1, 0, 0, 0))
    return p, ep, near


def test_a_fresh_box_spanning_the_image_centre_is_aligned_whatever_its_centre_says(monkeypatch):
    """The Ranchester box: clipped at the left edge, centre 124 px left of the image centre, the
    couch filling the frame. Centring it meant turning off the couch; spanning the centre column
    is alignment enough, and the near edge of the upholstery is the range that counts."""
    p, ep, near = locked_at_two_metres(monkeypatch)
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (0, 25, 392, 404))]
    command = p.plan(near)
    assert command.stop and p.closing.phase == "STOP"
    assert command.info["box_spans_centre"] is True and command.info["bbox_yaw_error_rad"] == 0.0
    assert command.info["measured_m"] <= 1.05 and command.info["reason"] == "fresh terminal target confirmation"
    assert p.closing.observed_near_m is not None and p.closing.observed_near_m <= command.info["measured_m"] + 1e-9


def test_an_exhausted_inspection_stops_when_the_target_was_seen_fresh_in_terminal_range(monkeypatch):
    p, ep, near = locked_at_two_metres(monkeypatch, max_reacquire_steps=3)
    # A box that does NOT span the centre: its centre says "turn", so the inspection turns, but the
    # target was fresh and within range from this spot -- that sighting is remembered.
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (40, 25, 300, 404))]
    turning = p.plan(near)
    assert not turning.stop and turning.info["target_visible"] and turning.info["measured_m"] <= 1.05
    assert p.closing.inspection_sighting == 2 and p.closing.inspection_started == 2
    p.detector.detect = lambda rgb: []
    for step in (3, 4):
        held = p.plan(replace(near, step=step))
        assert not held.stop and not held.waypoints
    final = p.plan(replace(near, step=5))
    assert final.stop and p.closing.phase == "STOP"
    assert final.info["reason"].startswith("inspection exhausted") and "action 2" in final.info["reason"]


# -- the walk to the stop distance (the approach before STOP: removed and restored on 2026-11-16) ---------------------
def decided_at(monkeypatch, x, depth, stop_within_m=0.9, **closing):
    """A chair locked two metres ahead; the agent stands at ``x`` seeing it fill the frame at ``depth``."""
    p, ep, _ = locked_at_two_metres(monkeypatch, stop_within_m=stop_within_m, **closing)
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (0, 25, 392, 404))]
    frame = replace(observation(ep, 2, depth=depth), pose=AgentPose(x, 0, 0, 0))
    return p, ep, frame


@pytest.mark.parametrize("lowest_m", [0.0, 1.0])
def test_without_a_stop_distance_the_stop_is_taken_on_the_deciding_frame(monkeypatch, lowest_m):
    """The method's own default: a deployment that names no success zone STOPs where it decided to, inside its
    terminal range, for a target on the floor and for a raised one alike. A benchmark's adapter names the zone."""
    assert TargetClosingSettings().stop_within_m == 0.0 and TargetClosingSettings().stop_measure == PLANAR
    p, ep, _ = locked_at_two_metres(monkeypatch)
    p.closing.lowest_m = lowest_m                                       # on the floor; a wall cabinet's underside
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (0, 25, 392, 404))]
    frame = replace(observation(ep, 2, depth=0.84), pose=AgentPose(0.75, 0, 0, 0))
    decided = p.plan(frame)
    assert decided.stop and not decided.waypoints and p.closing.phase == "STOP"
    assert decided.info["reason"] == "fresh terminal target confirmation" and "stop_approach" not in decided.info
    assert p.closing.stop_approach is None and p.closing.stop_approach_steps == 0
    # The record still says what either measure read where the STOP was decided: the planar range is the fresh
    # near edge, the Euclidean one lifts it by a raised underside (and by nothing for an object on the floor).
    record = p.episode_info()["target_closing"]
    read = record["stop_decision"]
    assert record["stop_approach"] is None and read["step"] == 2 and read["measured"] is True
    lift = p.closing.elevation_above_base(frame)                        # the lowest point the lock measured, above the floor
    assert (lift > 0.3) is bool(lowest_m), "the frame's own points may lower the underside; an object on the floor reads 0"
    assert read["planar_m"] == pytest.approx(decided.info["measured_m"], abs=1e-3)
    assert read["elevation_m"] == pytest.approx(lift, abs=1e-3)
    assert read["euclidean_m"] == pytest.approx(math.hypot(read["planar_m"], lift), abs=1e-3)
    assert read["memory_m"] == pytest.approx(math.dist((0.75, 0.0), p.closing.xyz[:2]), abs=1e-3)


def test_a_decided_stop_inside_the_stop_distance_is_taken_at_once(monkeypatch):
    """The near edge read at 0.84 m against a 0.9 m stop distance: the agent already stands where it must."""
    p, ep, frame = decided_at(monkeypatch, x=0.75, depth=0.84)
    decided = p.plan(frame)
    assert decided.stop and p.closing.phase == "STOP" and decided.info["reason"] == "fresh terminal target confirmation"
    stage = decided.info["stop_approach"]
    assert stage["within"] is True and stage["steps"] == 0 and stage["near_m"] == pytest.approx(decided.info["measured_m"], abs=1e-3)
    assert stage["ended"].endswith("within 0.90 m") and stage["measure"] == "planar" and stage["range_m"] <= 0.9
    assert p.closing.stop_approaches == 0 and p.closing.stop_approach_steps == 0, "no walk was needed: none is counted"


def test_a_decided_stop_beyond_the_stop_distance_walks_on_to_it_without_consulting_a_frame(monkeypatch):
    """The STOP is decided inside the terminal range (1.05 m) and the zone the benchmark defines is nearer
    (0.9 m): the agent walks straight on and STOPs when its own range reads within it, whatever the detector
    shows meanwhile. An agent that knows by its depth how far the target stands does not stop a decimetre short."""
    p, ep, frame = decided_at(monkeypatch, x=0.75, depth=1.0)
    converter = DiscreteActionConverter(ep.action_spec, p.converter_params)
    first = p.plan(frame)
    assert not first.stop and first.waypoints and p.closing.phase == "ADVANCE"
    stage = first.info["stop_approach"]
    near = stage["near_m"]
    assert 0.9 < near <= 1.05 and stage["within"] is False and stage["steps"] == 0 and stage["ended"] is None
    assert first.info["reason"].startswith("STOP decided at action 2 (fresh terminal target confirmation): the target stands ")
    assert first.info["reason"].endswith("beyond the stop distance of 0.90 m; step 1 toward it before the STOP")
    assert converter.step(frame.pose, first).action == DiscreteAction.MOVE_FORWARD
    memory = tuple(p.closing.xyz)
    p.notify_action(frame, DiscreteAction.MOVE_FORWARD)
    p.detector.detect = lambda rgb: []                       # the frames after the decision are not evidence
    final = p.plan(replace(frame, step=3, pose=AgentPose(1.0, 0, 0, 0)))
    assert final.stop and p.closing.phase == "STOP" and final.info["reason"] == "fresh terminal target confirmation"
    stage = final.info["stop_approach"]
    assert stage["steps"] == 1 and stage["walked_m"] == 0.25 and stage["within"] is True
    # The deciding frame's near edge, placed on the line to the memory and carried forward by the agent's own step
    # (the memory stands a few degrees off the heading, so the step closes a hair under its whole 0.25 m).
    assert near - 0.25 <= stage["near_m"] <= near - 0.24
    assert stage["ended"] == "the target stands %.2f m away, within 0.90 m" % stage["range_m"]
    assert tuple(p.closing.xyz) == memory and p.closing.releases == 0 and p.closing.last_seen == 2
    record = p.episode_info()["target_closing"]
    assert (record["stop_approaches"], record["stop_approach_steps"], record["stop_approach_shortfalls"]) == (1, 1, 0)
    assert record["stop_approach"] == {"decided": 2, "steps": 1, "actions": 1, "blocked": False, "within": True,
                                       "ended": stage["ended"], "range_m": stage["range_m"]}
    assert record["stop_decision"]["step"] == 2 and record["stop_decision"]["planar_m"] == near, "... and where it was decided"
    assert record["stop_decision"]["planar_m"] > 0.9 >= record["stop_approach"]["range_m"]


def test_under_the_euclidean_measure_a_raised_target_is_stood_under_more_closely(monkeypatch):
    """MP3D's metre is 3-D from the floor: a wall cabinet whose underside is 0.6 m up is within 0.9 m of the floor
    point only inside 0.67 m in the plane, where a chair is at 0.9 m. 2azQ1b91cZZ/000025 STOPped 0.92 m in the
    plane from a cabinet 0.88 m up -- 1.27 m in 3-D, 0.32 m from the nearest view point. The planar measure
    (HM3D's metre) reads the same frame as within and STOPs on it."""
    p, ep, frame = decided_at(monkeypatch, x=0.75, depth=0.84, stop_measure=EUCLIDEAN)
    assert p.plan(frame).stop, "a chair on the floor: 0.84 m is 0.84 m by either measure"
    closing = p.closing
    closing.stop_approach, closing.phase = None, "INSPECT"
    closing.xyz = (2.0, 0.0, 1.2)
    closing.lowest_m = 0.6 + frame.pose.z                           # the underside, 0.6 m above the floor under the agent
    first = closing._terminal(frame, 1.25, 0.84, {"reason": "test"})
    stage = first.info["stop_approach"]
    assert first.waypoints and closing.phase == "ADVANCE" and stage["elevation_m"] == 0.6 and stage["near_m"] == 0.84
    assert stage["range_m"] == pytest.approx(math.hypot(0.84, 0.6), abs=1e-3) and stage["measure"] == "euclidean"
    assert "the target stands 1.03 m away (0.84 m in the plane, 0.60 m up), beyond the stop distance of 0.90 m" in first.info["reason"]
    closing.note_action(DiscreteAction.MOVE_FORWARD)
    final = closing._stop_approach_step(replace(frame, step=3, pose=AgentPose(1.0, 0, 0, 0)))
    assert final.stop and final.info["stop_approach"]["near_m"] == 0.59 and final.info["stop_approach"]["within"] is True
    assert final.info["stop_approach"]["ended"] == "the target stands 0.84 m away (0.59 m in the plane, 0.60 m up), within 0.90 m"
    # The planar measure reads the deciding frame as within, and so does an underside too low to count as raised.
    planar, ep, frame = decided_at(monkeypatch, x=0.75, depth=0.84)
    planar.closing.lowest_m = 0.6 + frame.pose.z
    assert planar.plan(frame).stop and planar.closing.stop_approach_steps == 0
    low, ep, frame = decided_at(monkeypatch, x=0.75, depth=0.84, stop_measure=EUCLIDEAN)
    low.closing.lowest_m = 0.25 + frame.pose.z                      # a chair whose legs the mask dropped: its seat
    assert low.closing.elevation_above_base(frame) == 0.0 and low.plan(frame).stop
    assert TargetClosingSettings().stop_elevation_min_m == 0.30


def test_a_target_raised_beyond_the_stop_distance_is_stood_under_as_closely_as_the_body_gets(monkeypatch):
    """A picture whose underside is 0.95 m up: no place on the floor is within 0.9 m of it, so the walk goes on
    until the memory would stand under ``stop_approach_min_range_m`` (0.45 m) after another step, and the STOP
    is taken there, short of the criterion -- counted as a shortfall."""
    p, ep, frame = decided_at(monkeypatch, x=0.75, depth=0.84, stop_measure=EUCLIDEAN)
    assert p.plan(frame).stop
    closing = p.closing
    closing.stop_approach, closing.phase = None, "INSPECT"
    closing.xyz = (2.0, 0.0, 1.5)
    closing.lowest_m = 0.95 + frame.pose.z
    assert closing._terminal(frame, 1.25, 1.0, {"reason": "test"}).waypoints
    for step, x in ((3, 1.0), (4, 1.25)):
        closing.note_action(DiscreteAction.MOVE_FORWARD)
        assert closing._stop_approach_step(replace(frame, step=step, pose=AgentPose(x, 0, 0, 0))).waypoints
    closing.note_action(DiscreteAction.MOVE_FORWARD)
    final = closing._stop_approach_step(replace(frame, step=5, pose=AgentPose(1.5, 0, 0, 0)))
    stage = final.info["stop_approach"]
    assert final.stop and stage["steps"] == 3 and stage["within"] is False and stage["memory_m"] == 0.5
    assert stage["ended"] == "the memory would stand 0.25 m away after another step"
    assert closing.stop_approaches == 1 and closing.stop_approach_shortfalls == 1


def test_the_walk_to_the_stop_distance_ends_at_once_on_a_blocked_step(monkeypatch):
    p, ep, frame = decided_at(monkeypatch, x=0.75, depth=1.0)
    assert p.plan(frame).waypoints
    p.notify_action(frame, DiscreteAction.MOVE_FORWARD)
    p.notify_blocked(frame)                                   # the simulator refused the step: the pose is unchanged
    final = p.plan(replace(frame, step=3))
    assert final.stop and final.info["stop_approach"]["ended"] == "a step was blocked"
    assert final.info["stop_approach"]["blocked"] is True and final.info["stop_approach"]["walked_m"] == 0.0
    assert p.closing.stop_approach_shortfalls == 1, "as near as the body gets, and counted"


@pytest.mark.parametrize("refused", [False, True])
def test_oblique_finish_turns_on_observed_floor_and_attempts_only_one_stride(monkeypatch, refused):
    p, ep, obs = decided_at(monkeypatch, x=0.75, depth=1.0, stop_within_m=0.4, stop_sidestep=True)
    assert p.plan(obs).waypoints
    c = p.closing
    c.note_action(DiscreteAction.MOVE_FORWARD)
    c.note_blocked()
    converter = DiscreteActionConverter(ep.action_spec, p.converter_params)
    actions = []
    for step in range(obs.step + 1, obs.step + 8):
        obs = replace(obs, step=step)
        cmd = c._stop_approach_step(obs)
        if cmd.stop:
            break
        action = converter.step(obs.pose, cmd).action
        actions.append(action)
        c.note_action(action)
        if action == DiscreteAction.MOVE_FORWARD and refused:
            c.note_blocked()
        else:
            obs = replace(obs, pose=apply_action(obs.pose, action, ep.action_spec))
    assert cmd.stop and actions[-1] == DiscreteAction.MOVE_FORWARD
    assert actions[:-1] and set(actions[:-1]) <= {DiscreteAction.TURN_LEFT, DiscreteAction.TURN_RIGHT}
    assert cmd.info["stop_approach"]["ended"] == ("the oblique step was blocked" if refused else "one oblique step taken")


@pytest.mark.parametrize("hazard", ["unknown", "inside_guard", "last_two_actions"])
def test_no_oblique_finish_without_clearance_or_room_to_turn_step_and_stop(monkeypatch, hazard):
    p, ep, obs = decided_at(monkeypatch, x=0.75, depth=1.0, stop_within_m=0.4, stop_sidestep=True)
    assert p.plan(obs).waypoints
    c = p.closing
    c.note_action(DiscreteAction.MOVE_FORWARD)
    c.note_blocked()
    if hazard == "unknown":
        grid = p.last_world
        p.last_world = OccupancyGrid2D(np.full_like(grid.grid, grid.values.unknown), grid.params)
    elif hazard == "inside_guard":
        c.xyz = (obs.pose.x + 0.29, obs.pose.y, 0.0)
    else:
        p.episode = replace(ep, max_steps=obs.step + 3)
    assert c._stop_approach_step(replace(obs, step=obs.step + 1)).stop
    assert "sidestep" not in c.stop_approach


def test_the_walk_to_the_stop_distance_is_bounded_in_steps_and_in_actions(monkeypatch):
    p, ep, frame = decided_at(monkeypatch, x=0.75, depth=1.0, stop_approach_max_steps=1, stop_approach_max_actions=2)
    assert p.plan(frame).waypoints
    closing = p.closing
    closing.note_action(DiscreteAction.MOVE_FORWARD)
    closing.stop_approach["near_xy"] = (9.0, 0.0)             # a near edge that stays out of reach
    final = closing._stop_approach_step(replace(frame, step=3, pose=AgentPose(1.0, 0, 0, 0)))
    assert final.stop and final.info["stop_approach"]["ended"] == "1 step(s) taken"
    # Without the hooks (an executor that reports nothing) the action bound ends it.
    p, ep, frame = decided_at(monkeypatch, x=0.75, depth=1.0, stop_approach_max_steps=2, stop_approach_max_actions=2)
    assert p.plan(frame).waypoints and p.plan(replace(frame, step=3)).waypoints
    final = p.plan(replace(frame, step=4))
    assert final.stop and final.info["stop_approach"]["ended"] == "2 actions spent"
    for bad in ({"stop_approach_max_steps": 0}, {"stop_approach_max_steps": 3, "stop_approach_max_actions": 2},
                {"stop_within_m": -0.1}, {"stop_within_m": 1.2}, {"stop_measure": "geodesic"},
                {"stop_elevation_min_m": -0.1}, {"stop_approach_min_range_m": float("nan")}):
        with pytest.raises(ValueError):
            TargetClosingSettings(**bad)


def test_the_walk_aims_along_the_heading_within_a_turn_and_at_the_memory_beyond_it(monkeypatch):
    p, ep, frame = decided_at(monkeypatch, x=0.75, depth=1.0)
    off = replace(frame, pose=AgentPose(0.75, 0, 0, math.radians(20)))
    first = p.plan(off)
    here, ahead = first.waypoints
    assert math.atan2(ahead[1] - here[1], ahead[0] - here[0]) == pytest.approx(math.radians(20)), "the heading that framed it"
    q, ep, frame = decided_at(monkeypatch, x=0.75, depth=1.0)
    assert q.plan(frame).waypoints
    turned = q.closing._stop_approach_step(replace(frame, step=3, pose=AgentPose(0.75, 0, 0, math.radians(50))))
    here, ahead = turned.waypoints
    memory = math.atan2(q.closing.xyz[1] - here[1], q.closing.xyz[0] - here[0])
    assert math.atan2(ahead[1] - here[1], ahead[0] - here[0]) == pytest.approx(memory), "more than a turn off: at the memory"
    away = q.closing._stop_approach_step(replace(frame, step=4, pose=AgentPose(0.75, 0, 0, math.radians(120))))
    off_deg = math.degrees(abs(memory - math.radians(120)))
    assert away.stop and away.info["stop_approach"]["ended"] == "the memory is %.0f degrees off the heading" % off_deg
    assert off_deg > 90, "over a quarter turn off is not a step forward"


def test_the_standoff_is_on_the_side_the_target_was_seen_from_whatever_its_surface(monkeypatch):
    """From 2026-11-10 to 2026-11-16 a raised target whose depth pixels fitted a standing plane -- a picture --
    had its standoff ring tried about the plane's normal first, and an in-range STOP from beside it was deferred,
    because the evaluator's view points of a thin object lie only in front of it. The ring is the agent's own
    bearing again, for every target, and no sighting carries a plane."""
    from sparx_agency.core.planning.object_search.perception.projection import observed_objects
    p, ep, _ = locked_at_three_metres(monkeypatch)
    p.closing.lowest_m = 1.2                                            # a picture's underside
    p.plan(observation(ep, 2, depth=3))
    goal, memory = p.closing.path.goal_xyz, p.closing.xyz
    assert goal is not None and goal[0] < memory[0] and abs(goal[1] - memory[1]) < 0.2, "between the agent and the target"
    rows = []
    list(observed_objects(observation(ep, 0, depth=2), [DetectionWire("chair", .9, (280, 200, 360, 280))], 0.3, rows))
    assert rows[-1]["status"] == "projected" and "face_normal_xy" not in rows[-1]


def test_the_walk_to_the_stop_distance_never_runs_past_the_episodes_action_budget(monkeypatch):
    """A decided STOP must be CALLED: a walk that used up the last actions of the budget would end the episode
    without one. Decided on the budget's last action the STOP is taken on it; decided one action earlier, one
    step is walked and the STOP follows whatever the range reads."""
    p, ep, frame = decided_at(monkeypatch, x=0.75, depth=1.0)
    p.episode = replace(ep, max_steps=3)                     # the deciding frame is action 2: the budget's last
    last = p.plan(frame)
    assert last.stop and p.closing.phase == "STOP" and last.info["reason"] == "fresh terminal target confirmation"
    stage = last.info["stop_approach"]
    assert stage["ended"] == "the action budget ends with this action" and stage["steps"] == 0 and stage["within"] is False
    assert p.closing.stop_approaches == 0 and p.closing.stop_approach_steps == 0, "no action was walked: no walk is counted"
    # One action earlier, with a stop distance three steps away: one step, then the STOP on the budget's last action.
    q, ep, frame = decided_at(monkeypatch, x=0.75, depth=1.0, stop_within_m=0.35)
    q.episode = replace(ep, max_steps=4)
    first = q.plan(frame)
    assert not first.stop and first.waypoints and q.closing.phase == "ADVANCE"
    q.notify_action(frame, DiscreteAction.MOVE_FORWARD)
    final = q.plan(replace(frame, step=3, pose=AgentPose(1.0, 0, 0, 0)))
    stage = final.info["stop_approach"]
    assert final.stop and stage["ended"] == "the action budget ends with this action"
    assert stage["steps"] == 1 and stage["within"] is False and stage["range_m"] > 0.35
    record = q.episode_info()["target_closing"]
    assert (record["stop_approaches"], record["stop_approach_steps"], record["stop_approach_shortfalls"]) == (1, 1, 1)
    # With the budget's room the same walk goes on.
    r, ep, frame = decided_at(monkeypatch, x=0.75, depth=1.0, stop_within_m=0.35)
    r.plan(frame)
    r.notify_action(frame, DiscreteAction.MOVE_FORWARD)
    assert not r.plan(replace(frame, step=3, pose=AgentPose(1.0, 0, 0, 0))).stop


def test_the_evaluator_shaped_settings_are_gone():
    """What was removed on 2026-11-16 and stays removed: the settings sized on recorded validation STOPs and view
    points (an unconditional step for a footprint evaluator, three steps under a raised target, the frontal
    standoff of raised planar targets). A policy config that still names one is refused, never silently ignored.
    What replaced them -- one distance and one measure per dataset -- is ``test_goal_zone.py``'s."""
    import importlib.util
    for gone in ({"stop_overshoot_steps": 0}, {"stop_overshoot_max_steps": 0}, {"stop_overshoot_within_m": 0.9},
                 {"stop_overshoot_min_range_m": 0.45}, {"stop_overshoot_max_actions": 5}, {"elevation_overshoot": False},
                 {"elevation_min_m": 0.3}, {"stop_overshoot_elevated_max_steps": 0}, {"frontal_standoff": False},
                 {"frontal_min_elevation_m": 0.6}, {"frontal_off_normal_deg": 35.0}, {"frontal_refine_deg": 45.0},
                 {"frontal_max_deferrals": 12}, {"frontal_inner_radii_m": (0.65, 0.45)}):
        with pytest.raises(TypeError):
            TargetClosingSettings(**gone)
    p, _ = setup_policy()
    record = p.episode_info()["target_closing"]
    for key in ("stop_overshoot", "overshoot_commands", "elevated_overshoot_steps", "frontal_standoffs",
                "frontal_deferrals", "frontal_reselections", "face_normal_xy"):
        assert key not in record
    for name in ("overshoot", "_overshoot_step", "_frontal_deferral", "frontal_normal", "off_normal_deg", "face_normal_xy"):
        assert not hasattr(p.closing, name)
    assert not hasattr(p.closing.path, "frontal") and not hasattr(type(p.closing.path), "WALL_OFFSETS_DEG")
    assert importlib.util.find_spec("sparx_agency.core.planning.object_search.perception.face_normal") is None


def test_an_exhausted_inspection_without_any_in_range_sighting_releases_the_lock_and_remembers_the_spot(monkeypatch):
    """Ranchester same-storey run: a sofa from four metres that was nothing from one. The lock was wrong;
    the episode must not end on it with the real couch 2.85 m away."""
    p, ep, near = locked_at_two_metres(monkeypatch, max_reacquire_steps=2)
    p.detector.detect = lambda rgb: []
    anchor = p.closing.anchor
    for step in (2, 3):
        assert not p.plan(replace(near, step=step)).stop
    command = p.plan(replace(near, step=4))
    assert not command.stop and command.info["kind"] == "target_released" and command.final_yaw is not None
    assert not command.waypoints, "one turn in place: the closing never explores, the next action is the search's"
    assert p.closing.inspection_sighting is None and not p.closing.active and not p.closing.locked
    assert p.closing.phase == "RELEASED" and p.closing.inspection_releases == 1 and p.closing.releases == 1
    assert p.closing.last_release == "inspection saw nothing"
    [(spot, floor, step, radius, why, stood)] = p.closing.rejected
    assert spot == anchor and step == 4 and radius == pytest.approx(2.0 * p.settings.target_closing.rejection_radius_m)
    assert why == "inspection saw nothing", "the memory keeps WHY: a failed inspection is never overridden"
    assert p.closing.rejected_near(anchor[:2], floor), "a landmark there is not worth another look"
    assert p.closing.rejected_near((anchor[0] + 1.5, anchor[1]), floor), "... within twice the plain radius"
    assert not p.closing.rejected_near((anchor[0] + 2.5, anchor[1]), floor)
    assert p._target_xy is None, "the legacy latch is cleared with the lock"
    assert p.closing.diagnostics()["rejected"][0]["radius_m"] == radius


def test_the_failed_inspection_release_can_be_switched_off(monkeypatch):
    p, ep, near = locked_at_two_metres(monkeypatch, max_reacquire_steps=2, release_on_failed_inspection=False)
    p.detector.detect = lambda rgb: []
    for step in (2, 3):
        assert not p.plan(replace(near, step=step)).stop
    with pytest.raises(RuntimeError, match="terminal visual confirmation"):
        p.plan(replace(near, step=4))
    assert p.closing.inspection_sighting is None and p.closing.phase == "FAILED"
    with pytest.raises(ValueError):
        TargetClosingSettings(release_on_failed_inspection="yes")
    with pytest.raises(ValueError):
        TargetClosingSettings(failed_inspection_radius_factor=0.0)


def test_an_inspection_that_tried_every_view_and_saw_nothing_releases_before_its_budget(monkeypatch):
    """The same-storey run spent 24 actions turning in place at a phantom. Three yaws (x pitches) once
    each is the whole inspection; nothing in any of them means nothing is there."""
    p, ep, near = locked_at_two_metres(monkeypatch, max_reacquire_steps=40)
    p.detector.detect = lambda rgb: []
    views = len(p.closing._inspection_views(p.closing._pitch(near, 0.9)))
    assert 3 <= views <= 9
    released_at, pose = None, near.pose
    for step in range(2, 40):
        command = p.plan(replace(near, step=step, pose=pose))
        assert not command.stop
        if p.closing.phase == "RELEASED":
            released_at = step
            break
        # The agent obeys: the commanded heading and pitch are the next frame's pose.
        pose = AgentPose(pose.x, pose.y, pose.z,
                         pose.yaw if command.final_yaw is None else float(command.final_yaw),
                         pose.camera_pitch if command.camera_pitch is None else float(command.camera_pitch))
    assert released_at is not None and released_at - 2 < 40, "released well inside the budget"
    assert released_at - 2 <= 2 * views + 1, "one or two actions per view: the turn and the tilt"
    assert p.closing.last_release == "inspection saw nothing in any view" and p.closing.inspection_releases == 1
    assert command.info["kind"] == "target_released"


def test_a_confirmed_object_of_another_class_at_the_anchor_is_a_second_object_and_the_lock_stands(monkeypatch):
    """Until 2026-10-07 four ``bed`` observations at a locked chair's anchor voted the chair into a bed and the
    map released the lock ("contradicted by the map"). Classes never merge now: the bed is a second
    landmark beside the chair, the map has no contradiction to make, and the lock stands."""
    p, ep, near = locked_at_two_metres(monkeypatch)
    anchor = p.closing.anchor
    chair = p.landmarks.all_landmarks()[0]
    for frame in range(10, 14):
        p.landmarks.observe("bed", anchor[:2], frame_id=frame, radius_m=chair.radius_m)
    classes = sorted(lm.class_name for lm in p.landmarks.confirmed())
    assert classes == ["bed", "chair"] and chair.class_name == "chair" and chair.votes == {}
    p.detector.detect = lambda rgb: []
    obs = replace(near, step=2)
    p.perception.observe(obs)
    p.closing.observe(obs)                                          # the policy's own order: perceive, then the closing
    assert p.closing.active and p.closing.locked and p.closing.phase != "RELEASED"
    assert p.closing.map_releases == 0 and p.closing.last_release is None and p.closing.rejected == []
    from sparx_agency.core.planning.object_search.perception.cycle import contradicted_by_map
    assert contradicted_by_map(p, "chair", anchor) is None, "no class vote, no contradiction"
    # The library's voting mode keeps the historical release available for whoever wires it.
    from sparx_agency.core.mapping.objects.landmarks import ObjectLandmarkMap
    voting = ObjectLandmarkMap(nearest_match=True, class_votes=True, footprint_iou=0.15)
    for frame in range(5):
        lm = voting.observe("bed", (0.0, 0.0), frame_id=frame, radius_m=0.8)
    assert voting.observe("sofa", (0.1, 0.0), frame_id=5, radius_m=0.8) is lm and lm.class_name == "bed"


def test_the_exhausted_inspection_stop_can_be_switched_off(monkeypatch):
    p, ep, near = locked_at_two_metres(monkeypatch, max_reacquire_steps=3, stop_on_exhausted_inspection=False,
                                       release_on_failed_inspection=False)
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (40, 25, 300, 404))]
    assert not p.plan(near).stop and p.closing.inspection_sighting == 2
    p.detector.detect = lambda rgb: []
    p.plan(replace(near, step=3))
    p.plan(replace(near, step=4))
    with pytest.raises(RuntimeError, match="terminal visual confirmation"):
        p.plan(replace(near, step=5))
    with pytest.raises(ValueError):
        TargetClosingSettings(stop_on_exhausted_inspection="yes")
    # With the release on, an in-range sighting still ends in a release rather than an error when STOP is off:
    # the target WAS seen from here, so the spot is remembered and the search goes on.
    p, ep, near = locked_at_two_metres(monkeypatch, max_reacquire_steps=3, stop_on_exhausted_inspection=False)
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (40, 25, 300, 404))]
    assert not p.plan(near).stop
    p.detector.detect = lambda rgb: []
    p.plan(replace(near, step=3))
    p.plan(replace(near, step=4))
    assert not p.plan(replace(near, step=5)).stop and p.closing.phase == "RELEASED"


def test_a_border_clipped_box_feeds_no_legacy_target_evidence_either():
    """The Ranchester upstairs run: a 48 px sliver at the left edge the takeover refused, which the
    older target-evidence path then pursued for nine actions. One gate for both."""
    p, ep = setup_policy()
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (0, 273, 48, 479))]
    for step in range(3):
        command = p.plan(observation(ep, step, depth=3))
        assert not command.stop and command.info.get("kind") != "target"
    assert not p.closing.active and p._target_xy is None and p._target_id is None
    assert p.perception.counts["border_clipped_evidence"] >= 1
    assert [row["target_evidence"] for row in p.perception.projections if row.get("status") == "fused"] == ["border_clipped"]
    assert p.landmarks.all_landmarks(), "the object is still mapped -- it is only not pursued"


def test_a_released_spot_does_not_block_a_close_view_of_the_same_object():
    """Ranchester attempt 3: the couch released at 3.8 m from the stair head was never re-verified
    from 1 m, twice, and the episode was lost on that. A close view is new evidence."""
    p, ep = setup_policy(target_closing={"max_verify_steps": 2})
    p.plan(observation(ep, 0, depth=3.5))                              # a far candidate, 3.5 m ahead
    assert p.closing.active and not p.closing.locked
    p.detector.detect = lambda rgb: []
    p.plan(observation(ep, 1, depth=3.5))
    p.plan(observation(ep, 2, depth=3.5))
    assert not p.closing.active and p.closing.releases == 1
    spot = p.closing.rejected[0][0]
    # Seen again from the same place, under the override confidence: the memory holds.
    p.detector.detect = lambda rgb: [DetectionWire("chair", .7, (280, 200, 360, 280))]
    p.plan(observation(ep, 3, depth=3.5))
    assert not p.closing.active
    # Seen from 1.2 m, standing 2.3 m closer: the same spot, a new view -- the takeover starts.
    near = replace(observation(ep, 4, depth=1.2), pose=AgentPose(2.3, 0, 0, 0))
    p.plan(near)
    assert p.closing.active and math.dist(p.closing.anchor[:2], spot[:2]) < p.settings.target_closing.rejection_radius_m


def test_an_overwhelming_box_starts_a_takeover_past_an_unverified_release_but_not_past_a_failed_inspection(monkeypatch):
    """Allensville toilet, actions 45-53: a 0.95-0.97 toilet in plain view at 2.4 m, refused nine frames
    running because a wrongly outvoted lock was remembered 2 m around it. The detector's word at 0.80 and
    up is not a flicker; the memory of a close look that saw nothing, or a stalled approach, still holds."""
    p, ep = setup_policy(target_closing={"max_verify_steps": 2, "release_cooldown_actions": 10})
    p.plan(observation(ep, 0, depth=3.5))
    p.detector.detect = lambda rgb: []
    p.plan(observation(ep, 1, depth=3.5))
    p.plan(observation(ep, 2, depth=3.5))
    assert not p.closing.active and p.closing.last_release == "unverified" and p.closing.rejected[0][4] == "unverified"
    # The same spot at 0.7 during the cooldown: refused, as before.
    p.detector.detect = lambda rgb: [DetectionWire("chair", .7, (280, 200, 360, 280))]
    p.plan(observation(ep, 3, depth=3.5))
    assert not p.closing.active and p.closing.overrides == 0
    # At 0.9: the override starts the takeover past the memory AND the cooldown.
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (280, 200, 360, 280))]
    p.plan(observation(ep, 4, depth=3.5))
    assert p.closing.active and p.closing.overrides == 1
    # A spot released by a failed inspection is never overridden.
    p, ep, near = locked_at_two_metres(monkeypatch, max_reacquire_steps=2)
    p.detector.detect = lambda rgb: []
    for step in (2, 3, 4):
        p.plan(replace(near, step=step))
    assert not p.closing.active and p.closing.last_release.startswith("inspection saw nothing")
    p.detector.detect = lambda rgb: [DetectionWire("chair", .95, (280, 200, 360, 280))]
    far = replace(observation(ep, 5, depth=3.0), pose=AgentPose(-1.0, 0, 0, 0))     # the same spot, from 3 m
    try:
        p.plan(far)
    except AssertionError:
        pass                                   # the frozen search was handed the action: no takeover started
    assert not p.closing.active and p.closing.overrides == 0
    with pytest.raises(ValueError):
        TargetClosingSettings(override_confidence=0.4)
    off = TargetClosingSettings(override_confidence=1.0)
    assert off.override_confidence == 1.0


def test_the_association_radius_grows_with_range_for_a_far_object():
    p, ep = setup_policy()
    s = p.settings.target_closing
    p.plan(observation(ep, 0, depth=4.0))                              # anchor 4 m ahead
    assert p.closing.active and p.closing.anchor is not None
    # Next frame the visible part of the long object is 0.7 m to the side: beyond the plain radius,
    # within the range-grown one (0.5 + 0.15 * 2 = 0.8 m).
    shifted_column = 320 + int(0.7 / 4.0 * ep.camera.intrinsics.fx)
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (shifted_column - 40, 200, shifted_column + 40, 280))]
    p.plan(observation(ep, 1, depth=4.0))
    assert p.closing.locked, "two consecutive frames of one long object at four metres"
    assert 0.5 < math.dist(p.closing.anchor[:2], p.closing.observed_xyz[:2]) < 0.8
    with pytest.raises(ValueError):
        TargetClosingSettings(association_range_gain=-0.1)
    with pytest.raises(ValueError):
        TargetClosingSettings(rejection_min_range_m=0.0)
    assert s.rejection_min_range_m == 2.0 and s.association_range_gain == 0.15


def test_verification_faces_a_visible_candidate_and_steps_towards_it_instead_of_sweeping():
    """Ranchester attempt 4: the +-30-degree sweep put a candidate three metres away at the frame's edge
    on every other frame, the consecutive count never reached two, and twelve-step verifications
    repeated from one spot six times. A visible candidate is faced; a centred one is approached."""
    p, ep = setup_policy()
    # Well off-centre to the left (34 degrees, beyond one turn) and far: the first action turns to face the box.
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (20, 200, 100, 280))]
    turning = p.plan(observation(ep, 0, depth=3.5))
    assert p.closing.active and not p.closing.locked and turning.info["target_visible"]
    assert turning.waypoints == () and turning.final_yaw is not None and turning.final_yaw > 0.1
    # Within one turn of the centre (18 degrees; Hanson 2026-10-05, a chair seen at one yaw only): a step,
    # not a turn -- the box stays in the frame and the next frame can be the consecutive one.
    p1, _ = setup_policy()
    p1.detector.detect = lambda rgb: [DetectionWire("chair", .9, (150, 200, 230, 280))]
    nudging = p1.plan(observation(ep, 0, depth=3.5))
    assert nudging.info.get("verify_step") == "towards the candidate" and nudging.waypoints
    # Centred and far: one step towards it, no sweep away from it.
    p2, _ = setup_policy()
    p2.detector.detect = lambda rgb: [DetectionWire("chair", .9, (280, 200, 360, 280))]
    stepping = p2.plan(observation(ep, 0, depth=3.5))
    assert stepping.info.get("verify_step") == "towards the candidate" and stepping.waypoints
    assert math.dist(stepping.waypoints[-1], (0.0, 0.0)) == pytest.approx(2 * ep.action_spec.forward_step_m)
    assert DiscreteActionConverter(ep.action_spec).step(AgentPose(0, 0, 0, 0), stepping).action == DiscreteAction.MOVE_FORWARD
    # Out of view: the sweep around the bearing, as before.
    p2.detector.detect = lambda rgb: []
    sweeping = p2.plan(observation(ep, 1, depth=3.5))
    assert sweeping.info["target_visible"] is False and sweeping.waypoints == () and sweeping.final_yaw is not None


def test_a_release_cools_far_candidates_but_not_close_ones():
    p, ep = setup_policy(target_closing={"max_verify_steps": 2, "release_cooldown_actions": 10})
    p.plan(observation(ep, 0, depth=3.5))
    p.detector.detect = lambda rgb: []
    p.plan(observation(ep, 1, depth=3.5))
    p.plan(observation(ep, 2, depth=3.5))
    assert not p.closing.active and p.closing.released_step == 2
    # A DIFFERENT far object two actions later, under the override confidence: cooling, no takeover.
    far_elsewhere = replace(observation(ep, 4, depth=3.5), pose=AgentPose(0, 0, 0, math.pi / 2))
    p.detector.detect = lambda rgb: [DetectionWire("chair", .7, (280, 200, 360, 280))]
    p.plan(far_elsewhere)
    assert not p.closing.active, "the search moves before it spends two more frames on a far candidate"
    # A close object during the cooldown: taken.
    close = replace(observation(ep, 5, depth=1.2), pose=AgentPose(0, 0, 0, math.pi))
    p.plan(close)
    assert p.closing.active
    with pytest.raises(ValueError):
        TargetClosingSettings(release_cooldown_actions=-1)



# -- a lock with no safe path: the footing sweep, then the spot is given up (2026-10-05) ----------
def tilt_episode(p, original):
    ep = replace(original, action_spec=MULTIFLOOR_PROTOCOL.actions())
    p.reset(ep, p.target)
    return ep


def drive(p, ep, converter, pose, step, boxes):
    """One action through the real converter (an idle step is the headless agent's TURN_LEFT); returns
    ``(command, action, pose after it)``."""
    p.detector.detect = lambda rgb: boxes
    obs = replace(observation(ep, step, depth=3.0), pose=pose)
    command = p.plan(obs)
    result = converter.step(pose, command)
    action = DiscreteAction.TURN_LEFT if result.idle else result.action      # STOP is 0: never read it as idle
    if p.closing.active:                                       # after a release the action is the frozen search's
        p.notify_action(obs, action)
    return command, action, apply_action(pose, action, ep.action_spec)


def test_a_locked_target_with_no_safe_path_maps_its_footing_then_gives_the_spot_up_without_a_rejection(monkeypatch):
    """Hanson/000002: spawned beside a bed with the plant in view 4.4 m away, 159 actions turning on
    'no safe target path'. The floor under the camera was unknown, and unknown is impassable."""
    p, original = setup_policy()
    ep = tilt_episode(p, original)
    freeze_global(monkeypatch, p)
    world = OccupancyGrid2D(np.full((200, 200), -1, np.int8), OccupancyGrid2DParams(.1, -10, -10))   # the blind disk: unknown
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)       # nothing observed: nowhere to stand
    converter, pose = DiscreteActionConverter(ep.action_spec), AgentPose(0, 0, 0, 0)
    box = [DetectionWire("chair", .9, (280, 200, 360, 280))]
    actions, phases = [], []
    for step in range(60):
        command, action, pose = drive(p, ep, converter, pose, step, box)
        actions.append(action)
        phases.append(p.closing.phase)
        if not p.closing.active:
            break
    assert p.closing.locked is False and p.closing.phase == "RELEASED"
    assert p.closing.footing_sweeps == 1 and "FOOTING" in phases
    assert actions.count(DiscreteAction.LOOK_DOWN) == 1 and actions.count(DiscreteAction.LOOK_UP) == 1
    turns = sum(1 for a in actions if a in (DiscreteAction.TURN_LEFT, DiscreteAction.TURN_RIGHT))
    assert turns >= 12, "a full circle at the footing pitch"
    assert pose.camera_pitch == pytest.approx(0.0), "the camera is level again when the lock is given up"
    assert len(actions) < 40, "not the 160-action closing bound"
    assert p.closing.boxed_releases == 1 and p.closing.rejected == [], "the target was not disproved, the spot was"
    assert p.closing.last_release == "no safe path from here"
    assert command.info["kind"] == "target_released" and "no safe path" in command.info["reason"]
    [spot] = p.closing.boxed_in
    assert math.dist(spot[0], (pose.x, pose.y)) < 0.5 and spot[1] == 0
    assert p.closing.diagnostics()["boxed_releases"] == 1 and p.closing.diagnostics()["boxed_in"][0]["floor_id"] == 0
    # From the same spot the same far candidate starts no new takeover; a metre away, past the cooldown, it does.
    step += 1
    for later in range(step, step + 20):
        p.closing.observe(replace(observation(ep, later, depth=3.0), pose=pose))
        assert not p.closing.active
    moved = replace(pose, x=pose.x + 1.5, y=pose.y + 1.5)
    p.closing.observe(replace(observation(ep, step + 25, depth=3.0), pose=moved))
    assert p.closing.active
    # On a floor already known around the feet there is nothing to sweep: the spot is given up without one.
    p, original = setup_policy()
    ep = tilt_episode(p, original)
    freeze_global(monkeypatch, p)
    known = walled_off()                                         # seen all round, and a wall before the target
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: known)
    converter, pose = DiscreteActionConverter(ep.action_spec), AgentPose(0, 0, 0, 0)
    for step in range(30):
        command, action, pose = drive(p, ep, converter, pose, step, box)
        if not p.closing.active:
            break
    assert p.closing.footing_sweeps == 0 and p.closing.boxed_releases == 1 and step <= 10
    assert p.closing.nearest_routes == 0 and p.closing.standoff_detours == 0, "nothing nearer to walk to, no way round"


def test_without_the_footing_sweep_a_pathless_lock_is_still_given_up_after_its_bound(monkeypatch):
    """``footing_sweep=False`` drops the sweep alone; the spot is given up after
    ``release_after_footing_steps`` pathless actions all the same. The no-tilt Gibson protocol
    (no LOOK actions) takes this path by construction."""
    p, original = setup_policy(target_closing={"footing_sweep": False})
    ep = tilt_episode(p, original)
    freeze_global(monkeypatch, p)
    world = walled_off()
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    converter, pose = DiscreteActionConverter(ep.action_spec), AgentPose(0, 0, 0, 0)
    box = [DetectionWire("chair", .9, (280, 200, 360, 280))]
    actions = []
    for step in range(30):
        command, action, pose = drive(p, ep, converter, pose, step, box)
        actions.append(action)
        if not p.closing.active:
            break
    assert DiscreteAction.LOOK_DOWN not in actions and p.closing.footing_sweeps == 0
    assert not p.closing.active and p.closing.boxed_releases == 1 and len(actions) <= 10
    # The Gibson protocol has no LOOK actions: the same release, no sweep asked for.
    p, ep = setup_policy()
    freeze_global(monkeypatch, p)
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    converter, pose = DiscreteActionConverter(ep.action_spec), AgentPose(0, 0, 0, 0)
    for step in range(30):
        command, action, pose = drive(p, ep, converter, pose, step, box)
        if not p.closing.active:
            break
    assert p.closing.boxed_releases == 1 and p.closing.footing_sweeps == 0 and step <= 10


@pytest.mark.parametrize("kwargs", [{"footing_after_steps": 0}, {"release_after_footing_steps": 0},
                                    {"boxed_in_radius_m": 0.0}, {"footing_sweep": "yes"},
                                    {"footing_unknown_fraction": 1.5}, {"footing_radius_m": 0.0}])
def test_footing_settings_are_validated(kwargs):
    with pytest.raises(ValueError):
        TargetClosingSettings(**kwargs)


# -- the sweep ends when a path appears; the pitch is the height's; a sighting STOPs at any pitch (2026-10-05) ------
def test_the_footing_sweep_is_cut_short_the_action_a_path_exists_and_the_approach_is_level(monkeypatch):
    """Hanson/000002, second fly: the sweep found the path at its third turn, but its pitch stood for the
    whole approach and the first inspection (owner FOOTING, 30 degrees down, actions 5-63)."""
    p, original = setup_policy()
    ep = tilt_episode(p, original)
    freeze_global(monkeypatch, p)
    unknown = OccupancyGrid2D(np.full((200, 200), -1, np.int8), OccupancyGrid2DParams(.1, -10, -10))
    known = OccupancyGrid2D(np.zeros((200, 200), np.int8), OccupancyGrid2DParams(.1, -10, -10))
    state = {"world": unknown, "path": False}
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: state["world"])
    converter, pose = DiscreteActionConverter(ep.action_spec), AgentPose(0, 0, 0, 0)
    box = [DetectionWire("chair", .9, (280, 200, 360, 280))]
    actions, owners = [], []
    for step in range(40):
        command, action, pose = drive(p, ep, converter, pose, step, box)
        actions.append(action)
        owners.append(command.info.get("camera", {}).get("owner"))
        if p.closing.phase == "FOOTING" and step >= 5 and not state["path"]:
            state["world"], state["path"] = known, True          # the floor is mapped and a standoff exists now
        if p.closing.phase in ("CLOSE", "CLOSE_OCCLUDED") and actions.count(DiscreteAction.MOVE_FORWARD) >= 2:
            break
    assert p.closing.footing_sweeps == 1 and p.closing.phase in ("CLOSE", "CLOSE_OCCLUDED")
    assert actions.count(DiscreteAction.LOOK_UP) == 1, "restored the action the path appeared, not after the circle"
    assert actions.count(DiscreteAction.TURN_LEFT) < 12, "the circle was cut short"
    assert pose.camera_pitch == pytest.approx(0.0) and owners[-1] == "TARGET_CLOSING", "the approach is level"
    assert not p.camera_control.footing and p.camera_control.inspection is None


def test_the_inspection_pitch_follows_the_targets_height_not_its_label(monkeypatch):
    """A potted plant in a metre-tall planter is at camera height; the camera stays level."""
    p, original = setup_policy()
    ep = replace(tilt_episode(p, original), target_category="potted plant")
    p.reset(ep, gibson_label_mapper().target_labels("potted plant"))
    freeze_global(monkeypatch, p)
    world = OccupancyGrid2D(np.zeros((200, 200), np.int8), OccupancyGrid2DParams(.1, -10, -10))
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    p.detector.detect = lambda rgb: [DetectionWire("potted plant", .9, (280, 200, 360, 280))]
    p.plan(replace(observation(ep, 0, depth=2), target_category="potted plant"))
    p.plan(replace(observation(ep, 1, depth=2), target_category="potted plant"))
    assert p.closing.locked and abs(p.closing.xyz[2] - ep.camera.height_m) < 0.2, "a box at the image centre is at camera height"
    near = replace(observation(ep, 2, depth=0.9), pose=AgentPose(1.1, 0, 0, 0), target_category="potted plant")
    command = p.plan(near)
    assert command.stop and command.info["reason"] == "fresh terminal target confirmation"
    assert p.closing._pitch(near, 0.9) == pytest.approx(0.0), "no look-down for an object at eye level"
    # A toilet 0.45 m up with the camera at 0.88 m is low by its height: the look-down stands.
    p, original = setup_policy()
    ep = replace(tilt_episode(p, original), target_category="toilet")
    p.reset(ep, gibson_label_mapper().target_labels("toilet"))
    p.closing.xyz = (1.0, 0.0, 0.45)
    assert p.closing._pitch(replace(observation(ep, 0), target_category="toilet"), 0.9) == pytest.approx(ep.action_spec.tilt_angle_rad)


def test_a_fresh_centred_in_range_sighting_stops_at_whatever_pitch_it_came(monkeypatch):
    """The Hanson toilet projected at 60 degrees down where its height predicted 30: twenty actions of
    LOOK_UP / LOOK_DOWN after a fresh, centred sighting at 0.91 m, until the budget STOPped."""
    # The synthetic toilet of this fixture stands at camera height, which the context check would
    # doubt (tested in test_target_context); the pitch mechanics are the point here.
    p, original = setup_policy(target_closing={"context_check": False})
    ep = replace(tilt_episode(p, original), target_category="toilet")
    p.reset(ep, gibson_label_mapper().target_labels("toilet"))
    freeze_global(monkeypatch, p)
    world = OccupancyGrid2D(np.zeros((200, 200), np.int8), OccupancyGrid2DParams(.1, -10, -10))
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    p.detector.detect = lambda rgb: [DetectionWire("toilet", .9, (280, 200, 360, 280))]
    p.plan(replace(observation(ep, 0, depth=2), target_category="toilet"))
    p.plan(replace(observation(ep, 1, depth=2), target_category="toilet"))
    assert p.closing.locked
    # A low target 0.8 m ahead: its height predicts 30 degrees down. The camera stands at 60, and a flat
    # 0.8 m depth along a ray pitched 60 degrees lands 0.42 m from the anchor: associated, fresh, in range.
    p.closing.xyz = p.closing.anchor = (1.9, 0.0, 0.3)
    pitched = replace(observation(ep, 2, depth=0.8), pose=AgentPose(1.1, 0, 0, 0, camera_pitch=2 * ep.action_spec.tilt_angle_rad),
                      target_category="toilet")
    assert p.closing._pitch(pitched, 0.8) == pytest.approx(ep.action_spec.tilt_angle_rad), "the prediction says 30"
    command = p.plan(pitched)
    assert command.stop and command.info["reason"] == "fresh terminal target confirmation"
    assert command.info["target_visible"] and command.info["measured_m"] <= 1.05


def test_the_legacy_target_evidence_does_not_walk_after_what_the_takeover_refused(monkeypatch):
    """Hanson/000001, second fly: the takeover released a far chair as unverified at action 18 and the
    legacy pursuit walked nine actions toward the same landmark, moving the agent off its warm-up spot."""
    p, ep = setup_policy(target_closing={"max_verify_steps": 2})
    p.detector.detect = lambda rgb: [DetectionWire("chair", .7, (280, 200, 360, 280))]
    p.plan(floored(observation(ep, 0, depth=3.5)))
    assert p.closing.active and not p.closing.locked
    p.detector.detect = lambda rgb: []
    p.plan(floored(observation(ep, 1, depth=3.5)))
    p.plan(floored(observation(ep, 2, depth=3.5)))
    assert not p.closing.active and p.closing.last_release == "unverified" and p.closing.rejected
    p.detector.detect = lambda rgb: [DetectionWire("chair", .7, (280, 200, 360, 280))]
    for step in (3, 4, 5):
        p.plan(floored(observation(ep, step, depth=3.5)))
    assert p._target_xy is None, "the released spot is not a legacy target either"
    assert p.perception.counts["refused_evidence"] >= 1
    assert any(row.get("target_evidence") == "refused_by_takeover" for row in p.perception.projections)
    assert not p.closing.active, "and the takeover itself still refuses it from here"


# -- the end-to-end review of 2026-10-05 (evening) ------------------------------------------------
def test_a_fresh_off_centre_sighting_at_another_pitch_is_centred_not_tilted_away(monkeypatch):
    """A toilet in view at 0 degrees, 20 degrees left of the centre column, where its height predicts a
    30-degree look-down: the converter tilts before it faces, so asking for the predicted pitch LOOKed
    away from the target and never turned -- LOOK_DOWN / LOOK_UP for the whole 24-action budget. The
    first move is the TURN. Since 2026-10-11 the centred, bottom-cut box then earns ONE centring
    LOOK_DOWN toward it before the STOP; this synthetic detector shows nothing once pitched, and the
    STOP is taken on the previous frame's evidence the very next action -- never a sweep."""
    p, original = setup_policy(target_closing={"context_check": False})      # an eye-level synthetic toilet, see above
    ep = replace(tilt_episode(p, original), target_category="toilet")
    p.reset(ep, gibson_label_mapper().target_labels("toilet"))
    freeze_global(monkeypatch, p)
    world = OccupancyGrid2D(np.zeros((200, 200), np.int8), OccupancyGrid2DParams(.1, -10, -10))
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    p.detector.detect = lambda rgb: [DetectionWire("toilet", .9, (280, 200, 360, 280))]
    p.plan(replace(observation(ep, 0, depth=2), target_category="toilet"))
    p.plan(replace(observation(ep, 1, depth=2), target_category="toilet"))
    assert p.closing.locked
    p.closing.xyz = p.closing.anchor = (1.9, 0.0, 0.3)                 # low: the prediction says 30 down
    converter, pose = DiscreteActionConverter(ep.action_spec), AgentPose(1.1, 0, 0, 0)
    k = ep.camera.intrinsics
    bearing = math.radians(20)                                          # the toilet 20 degrees left of the agent's heading

    row = k.cy + k.fy * (ep.camera.height_m - 0.3) / 0.8                 # a 0.3 m high object 0.8 m away, level camera

    def boxes(pose):
        """The box where a level camera at ``pose`` sees the toilet; nothing when the camera is pitched."""
        if abs(pose.camera_pitch) > 1e-6:
            return []
        column = k.cx - k.fx * math.tan(bearing - pose.yaw)
        return [DetectionWire("toilet", .9, (column - 40, min(row, k.height - 1) - 30, column + 40, min(row, k.height - 1)))]
    actions = []
    for step in range(2, 8):
        p.detector.detect = lambda rgb, pose=pose: boxes(pose)
        obs = replace(observation(ep, step, depth=0.8), pose=pose, target_category="toilet")
        command = p.plan(obs)
        if command.stop:
            break
        action = converter.step(pose, command).action
        actions.append(action)
        p.notify_action(obs, action)
        pose = apply_action(pose, action, ep.action_spec)
    assert command.stop and command.info["reason"].startswith("fresh terminal target confirmation")
    assert DiscreteAction.TURN_LEFT in actions[:2], "the first move centres the target at the pitch it was seen at"
    assert actions.count(DiscreteAction.LOOK_DOWN) <= 1 and DiscreteAction.LOOK_UP not in actions, (
        "at most the one centring tilt toward the bottom-cut box, never a sweep: %r" % (actions,))
    assert len(actions) <= 3 and p.closing.stop_centring_tilts == 1
    assert "the centring tilt lost the box, the sighting stands" in command.info["reason"]


def test_a_glance_in_force_is_aborted_when_a_takeover_starts(monkeypatch):
    """A cue glance toward a box at the frame edge is often what un-clips it; left in force it resumed,
    stale, after the release -- turns toward a yaw the cleared route no longer has."""
    p, ep = setup_policy()
    freeze_global(monkeypatch, p)
    p.glances.active = {"kind": "cue", "target": 1.0, "turns": 0, "started": 0, "class": "chair", "side": "right"}
    p.plan(observation(ep, 0, depth=2))
    assert p.closing.active
    assert p.glances.active is None and p.glances.stats["aborted"] == 1


def test_an_inspection_entered_early_steps_closer_when_the_fresh_range_is_beyond_the_limit(monkeypatch):
    """The filtered estimate read 1.0 m (an older, nearer reading averaged in) while every fresh frame
    measured the surface at 1.3 m: the agent stood still through the budget and released a target in
    plain view as 'inspection saw nothing'. Out of range and seen fresh means walk, not look."""
    p, ep = setup_policy(target_closing={"max_reacquire_steps": 4})
    freeze_global(monkeypatch, p)
    world = OccupancyGrid2D(np.zeros((200, 200), np.int8), OccupancyGrid2DParams(.1, -10, -10))
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    p.plan(observation(ep, 0, depth=2))
    p.plan(observation(ep, 1, depth=2))
    assert p.closing.locked
    p.closing.xyz = (1.6, 0.0, p.closing.xyz[2])                       # the filtered estimate: 0.5 m ahead of the agent at x=1.1
    here = AgentPose(1.1, 0, 0, 0)
    p.detector.detect = lambda rgb: []
    first = p.plan(replace(observation(ep, 2, depth=1.4), pose=here))
    assert p.closing.inspection_started == 2 and not first.stop, "the filtered estimate entered the inspection, unseen"
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (280, 200, 360, 280))]
    second = p.plan(replace(observation(ep, 3, depth=1.4), pose=here))   # the fresh surface: 1.4 m ahead, more than a step out
    assert p.closing.inspection_started is None and p.closing.inspection_resumptions == 1
    assert second.waypoints, "the approach resumed: a route toward the target, not another look"
    assert p.closing.active and p.closing.locked and not p.closing.rejected, "nothing was released"
    third = p.plan(replace(observation(ep, 4, depth=1.4), pose=here))
    assert p.closing.inspection_started is None and third.waypoints, "and a fresh out-of-range frame does not re-enter it"


def test_the_map_keeps_mapping_during_a_takeover_but_another_class_never_outvotes_the_lock(monkeypatch):
    """Until 2026-10-05 nothing fed the landmark map while the takeover walked in. Since 2026-10-07 classes
    never merge: a ``bed`` box at the locked chair's spot opens a bed landmark beside it instead of voting
    the chair into a bed, and the lock stands (the Allensville toilet was lost to exactly such a vote)."""
    p, ep = setup_policy(target_closing={"failed_inspection_radius_factor": 2.0})
    freeze_global(monkeypatch, p)
    world = OccupancyGrid2D(np.zeros((200, 200), np.int8), OccupancyGrid2DParams(.1, -10, -10))
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    p.plan(observation(ep, 0, depth=2))
    p.plan(observation(ep, 1, depth=2))
    assert p.closing.locked and p.landmarks.all_landmarks(), "the chair is on the map from the takeover's own frames"
    assert all(row.get("target_evidence") == "takeover_active" for row in p.perception.projections
               if row["status"] == "fused"), "the legacy evidence stands down while the takeover owns the target"
    assert p._target_id is None
    p.detector.detect = lambda rgb: [DetectionWire("bed", .95, (280, 200, 360, 280))]
    for step in range(2, 8):
        p.plan(observation(ep, step, depth=2))
        assert p.closing.active and p.closing.locked
    assert p.closing.map_releases == 0 and p.closing.last_release is None
    assert sorted(lm.class_name for lm in p.landmarks.all_landmarks()) == ["bed", "chair"], "two instances, no vote"
    assert p.perception.counts.get("outvoted_detections", 0) == 0 and not p.landmarks.class_votes


def test_the_closings_own_release_turn_is_not_charged_to_the_room_loop(monkeypatch):
    p, ep, near = locked_at_two_metres(monkeypatch, max_reacquire_steps=2)
    p.detector.detect = lambda rgb: []
    for step in (2, 3):
        p.plan(replace(near, step=step))
    released = p.plan(replace(near, step=4))
    assert not p.closing.active and released.info["kind"] == "target_released"
    charged = []
    monkeypatch.setattr(p.loop, "charge", lambda: charged.append(1))
    paused = []
    monkeypatch.setattr(p.supervisor, "pause", lambda seconds: paused.append(seconds))
    p.notify_action(replace(near, step=4), DiscreteAction.TURN_LEFT)
    assert charged == [] and paused == [p.settings.action_time_s]


def test_an_approach_that_goes_nowhere_releases_the_lock_before_the_closing_bound(monkeypatch):
    """Leonardo couch (2026-10-05): locked on a real sofa 4.6 m away, A* found a path every action and the
    follower pushed into an obstacle the map did not show for 160 actions, until the closing bound
    raised an agent error. Twenty CLOSE actions inside a 20 cm circle release the lock with a rejection."""
    p, ep = setup_policy(target_closing={"approach_stall_actions": 6})
    freeze_global(monkeypatch, p)
    world = OccupancyGrid2D(np.zeros((200, 200), np.int8), OccupancyGrid2DParams(.1, -10, -10))
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    p.plan(observation(ep, 0, depth=3.5))
    p.plan(observation(ep, 1, depth=3.5))
    assert p.closing.locked and p.closing.phase in ("CLOSE", "VERIFY")
    jitter = [(0.00, 0.00), (0.05, 0.02), (-0.03, 0.05), (0.06, -0.04), (0.02, 0.06), (-0.05, 0.01), (0.04, 0.03), (0.0, -0.05)]
    released = None
    for step, (dx, dy) in enumerate(jitter, 2):
        command = p.plan(replace(observation(ep, step, depth=3.5), pose=AgentPose(dx, dy, 0, 0)))
        if not p.closing.active:
            released = command
            break
    assert released is not None, "the lock was released by the stall clock"
    assert released.info["kind"] == "target_released" and "went nowhere" in released.info["reason"]
    assert p.closing.stall_releases == 1 and p.closing.last_release.startswith("approach stalled")
    assert p.closing.rejected, "a rejection: the same far candidate is not taken again from here"
    assert p.closing.failure is None, "no agent error"
    with pytest.raises(ValueError):
        TargetClosingSettings(approach_stall_actions=-1)
    with pytest.raises(ValueError):
        TargetClosingSettings(approach_stall_m=0.0)


def test_the_blocked_clock_survives_collision_jitter():
    """Leonardo toilet (2026-10-05): every blocked MOVE_FORWARD slid the agent 5-10 cm, and that reset the
    clock the BLOCKED verdict waits on; the agent jittered in a wedge for 350 actions."""
    p, ep = setup_policy()
    p.detector.detect = lambda rgb: []                                              # no takeover: the search owns the action
    p.plan(observation(ep, 0))
    p._blocked_since = 3.0
    p._last_pose = (0.0, 0.0)
    p.plan(replace(observation(ep, 1), pose=AgentPose(0.08, 0.05, 0, 0)))          # a collision slide
    assert p._blocked_since == 3.0, "a slide is not progress"
    p.plan(replace(observation(ep, 2), pose=AgentPose(0.30, 0.05, 0, 0)))          # a forward step's worth
    assert p._blocked_since is None, "a step clears the clock"


# -- the review of 2026-10-07: bounded re-takeovers, blind frames, the suspect's step, the locked frame ----
def test_a_near_candidate_released_from_this_spot_is_not_taken_over_again_until_the_agent_moves():
    """Twelve takeovers of one chair 1.5 m away in eighty actions, from one spot: a close view is new
    evidence from a NEW spot, the same evidence from the spot it was released at."""
    p, ep = setup_policy(target_closing={"max_verify_steps": 2})
    p.plan(observation(ep, 0, depth=1.5))
    assert p.closing.active and not p.closing.locked
    anchor = p.closing.anchor
    p.detector.detect = lambda rgb: []
    p.plan(observation(ep, 1, depth=1.5))
    p.plan(observation(ep, 2, depth=1.5))
    assert not p.closing.active and p.closing.releases == 1
    assert p.closing.rejected[0][5] == (0.0, 0.0), "the memory keeps where the agent stood"
    # The same box from the same spot: refused, however close.
    p.detector.detect = lambda rgb: [DetectionWire("chair", .7, (280, 200, 360, 280))]
    for step in (3, 4, 5):
        p.plan(observation(ep, step, depth=1.5))
    assert not p.closing.active and p.closing.same_spot_rejections == 3 and p.closing.releases == 1
    # From 1.2 m away (beyond boxed_in_radius_m) the same object is a new view: a takeover starts.
    moved = replace(observation(ep, 6, depth=1.5), pose=AgentPose(0.0, 1.2, 0, 0))
    p.plan(moved)
    assert p.closing.active and p.closing.same_spot_rejections == 3
    assert math.dist(p.closing.anchor[:2], anchor[:2]) > 1.0, "a different anchor from the new spot"
    assert p.episode_info()["target_closing"]["rejected"][0]["from_xy"] == [0.0, 0.0]


def test_a_detector_frame_in_back_off_is_no_evidence_and_pauses_the_closing_clocks(monkeypatch):
    """A transient detector failure during a correct lock used to read as 'target not seen': the
    inspection cycled blind and released the lock with a 2 m rejection around the real target."""
    p, ep, near = locked_at_two_metres(monkeypatch, max_verify_steps=3)
    assert p.closing.locked
    started = p.closing.started

    def broken(rgb):
        raise RuntimeError("detector away")

    p.detector.detect = broken
    for step in (2, 3, 4, 5):
        command = p.plan(replace(near, step=step))
        assert p.closing.active and p.closing.locked, "no evidence either way: the lock stands"
        assert command.info.get("blind") is True
    assert p.closing.blind_frames >= 1 and p.closing.releases == 0
    assert p.closing.started >= started + 1, "the clocks moved with the blind frames"
    assert p.closing.last_seen == 5, "the consecutive-frame chain is carried across the blind frames"
    # A frame that never had a candidate stays with the search: blind frames start nothing.
    q, eq = setup_policy()
    q.detector.detect = broken
    q.plan(observation(eq, 0, depth=2))
    assert not q.closing.active and q.closing.blind_frames == 0


def test_a_suspect_candidate_may_step_inside_the_terminal_range_to_earn_its_second_viewpoint():
    """A suspect lock needs two viewpoints 0.30 m apart; VERIFY only stepped while more than 1.25 m
    away, so a suspect first seen at 1.2 m held, turned and released for ever (52 frames held)."""
    p, ep = setup_policy()
    p.plan(observation(ep, 0, depth=1.2))
    assert p.closing.active and not p.closing.locked
    p.closing.suspect = "room:kitchen"
    command = p.plan(observation(ep, 1, depth=1.2))
    assert not p.closing.locked, "two frames from one spot do not lock a suspect"
    assert command.waypoints and command.info.get("verify_step") == "towards the candidate", "a step, not a hold"
    assert command.info.get("suspect") == "room:kitchen"
    plain, ep2 = setup_policy()
    plain.plan(observation(ep2, 0, depth=1.2))
    plain.plan(observation(ep2, 1, depth=1.2))
    assert plain.closing.locked, "an unsuspected candidate locks on its second frame"


def test_a_locked_target_without_a_path_is_kept_in_frame_rather_than_turned_away_from(monkeypatch):
    """The pathless wait held the centred target with a satisfied hold, which the headless agent
    executes as a turn, and the next frame turned back: 233 reversals in one Darden episode."""
    p, ep, near = locked_at_two_metres(monkeypatch, nearest_approaches=0)   # the wait itself, without the walk below
    monkeypatch.setattr(p.closing.path, "command", lambda *a, **kw: None)
    monkeypatch.setattr(p.camera_control, "begin_inspection", lambda *a, **kw: False)
    far = replace(observation(ep, 2, depth=1.6), pose=AgentPose(0.4, 0, 0, 0))    # 1.6 m off: not terminal
    command = p.plan(far)
    assert p.closing.locked and not command.stop
    assert command.info.get("verify_step", "").startswith(("look", "turn")), (
        "a frame that keeps the box whole, never an idle hold: %r" % (command.info,))


def test_a_locked_target_without_a_standoff_route_is_walked_toward_over_the_reachable_floor(monkeypatch):
    """The GT-oracle sweep of 2026-10-26 released 75 locked targets as 'no safe path from here' at a median
    4.1 m with the target in view. When no ring point has a route the reachable cell nearest the target is
    walked to first (``nearest_approaches``); the sweep and the release wait behind it."""
    p, ep, near = locked_at_two_metres(monkeypatch)
    monkeypatch.setattr(p.closing.path, "command", lambda *a, **kw: None)
    monkeypatch.setattr(p.camera_control, "begin_inspection", lambda *a, **kw: False)
    far = replace(observation(ep, 2, depth=1.6), pose=AgentPose(0.4, 0, 0, 0))
    command = p.plan(far)
    assert p.closing.locked and not command.stop and p.closing.phase == "CLOSE_NEAREST"
    assert command.info["kind"] == "target_closing" and command.info["phase"] == "target_close_nearest"
    assert command.waypoints and math.dist(command.waypoints[-1], (2.0, 0.0)) < 1.6 - p.closing.settings.nearest_progress_m
    assert p.closing.nearest_routes == 1 and p.closing.diagnostics()["nearest_routes"] == 1
    goal = p.closing.nearest_goal
    world = p.last_world
    assert world.is_free(*world.world_to_grid(*goal)) and goal == pytest.approx(world.grid_to_world(*world.world_to_grid(*goal)))
    assert command.waypoints[-1] == pytest.approx(goal), "planned to the standing cell itself: the planner did not move it"
    # The walk in force is kept on the next action rather than re-chosen; a map with a wall across the way
    # leaves nothing nearer to walk to, and the pathless wait of before stands.
    again = p.plan(replace(observation(ep, 3, depth=1.4), pose=AgentPose(0.6, 0, 0, 0)))
    assert p.closing.nearest_routes == 1 and again.info["phase"] == "target_close_nearest" and p.closing.nearest_goal == goal
    p.closing.nearest_goal, p.closing.nearest_tried = None, []
    walled = walled_off(x0=1.0, x1=1.2)
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: walled)
    held = p.plan(replace(observation(ep, 4, depth=1.4), pose=AgentPose(0.6, 0, 0, 0)))
    assert p.closing.nearest_routes == 1 and held.info.get("verify_step", "").startswith(("look", "turn"))


# -- the toilets of the 1,000-episode run (2026-10-11): the part of the object a frame shows moves -----------
def test_a_resighting_shifted_along_the_line_of_sight_is_the_same_object_and_one_shifted_across_it_is_not(monkeypatch):
    """Darden/000018 and /000193: from 2 m the depth patch landed on the toilet's bowl, from 1.3 m -- the box cut
    by the frame's lower edge -- on its tank, 0.47-0.49 m back ALONG the ray and 1.6-3.3 cm across it. A 0.50 m
    sphere about the anchor dropped every such frame (0.50-0.53 m) and the agent, standing beside the toilet,
    released it as 'saw nothing in any view'. Along the ray the gate is now the radius plus the object's depth;
    across it, as tight as before."""
    p, ep, near = locked_at_two_metres(monkeypatch)                      # anchor (2.0, 0, 0.88); the agent at (1.1, 0)
    deeper = replace(near, depth_m=np.full(near.depth_m.shape, 1.45, np.float32))   # the same box 0.55 m behind the anchor
    p.plan(deeper)
    assert p.closing.last_seen == 2, "0.55 m along the ray is the far part of the same object"
    assert p.closing.depth_associations == 1, "... and a sphere of 0.50 m would have dropped it"
    sideways = replace(near, step=3, depth_m=np.full(near.depth_m.shape, 1.6, np.float32))
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (426, 200, 506, 280))]   # 0.6 m to the right at 1.6 m
    p.plan(sideways)
    assert p.closing.last_seen == 2, "0.6 m across the ray, beyond the terminal reach, is another object"
    assert p.closing.depth_associations == 1 and p.closing.terminal_resightings == 0
    with pytest.raises(ValueError):
        TargetClosingSettings(association_depth_m=-0.1)


def test_a_centred_frame_one_step_outside_the_limit_is_stepped_by_the_inspection_not_resumed(monkeypatch):
    """00891-cvZr5TUy5C5/000006 re-run, actions 167-207: the inspection began on a left-clipped frame measuring
    1.046 m and turned to centre the box; the centred frame measured 1.071 m against the 1.05 m limit, the
    resumption rule handed it back to the approach, whose route began with the turn back -- forty-one actions of
    TURN_LEFT/TURN_RIGHT inside the success region, then the stall release. A centred frame within one forward
    step of the limit is the inspection's step rule's: one MOVE_FORWARD, and the next frame STOPs."""
    p, ep, near = locked_at_two_metres(monkeypatch)
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (40, 25, 300, 404))]          # off-centre, 1.0 m: in range
    first = p.plan(replace(near, depth_m=np.full(near.depth_m.shape, 1.0, np.float32)))
    assert p.closing.phase == "INSPECT" and p.closing.inspection_sighting == 2 and not first.stop and not first.waypoints
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (280, 200, 360, 280))]        # centred, 1.07 m: a step out
    second = p.plan(replace(near, step=3, depth_m=np.full(near.depth_m.shape, 1.07, np.float32)))
    assert p.closing.inspection_started == 2 and p.closing.inspection_resumptions == 0, "the inspection was not cancelled"
    assert p.closing.step_out_inspections_kept == 1 and p.closing.inspection_stepped == 1
    assert "inspect_step" in second.info and second.waypoints and not second.stop
    assert DiscreteActionConverter(ep.action_spec).step(AgentPose(1.1, 0, 0, 0), second).action == DiscreteAction.MOVE_FORWARD
    third = p.plan(replace(near, step=4, depth_m=np.full(near.depth_m.shape, 0.82, np.float32), pose=AgentPose(1.35, 0, 0, 0)))
    assert third.stop and third.info["reason"] == "fresh terminal target confirmation" and third.info["measured_m"] <= 1.05
    assert p.closing.diagnostics()["step_out_inspections_kept"] == 1
    # The step rule's budget bounds it: with no steps left the resumption owns the frame as before.
    q, ep2, near2 = locked_at_two_metres(monkeypatch, inspection_max_steps=0)
    q.detector.detect = lambda rgb: [DetectionWire("chair", .9, (40, 25, 300, 404))]
    q.plan(replace(near2, depth_m=np.full(near2.depth_m.shape, 1.0, np.float32)))
    q.detector.detect = lambda rgb: [DetectionWire("chair", .9, (280, 200, 360, 280))]
    q.plan(replace(near2, step=3, depth_m=np.full(near2.depth_m.shape, 1.07, np.float32)))
    assert q.closing.inspection_started is None and q.closing.inspection_resumptions == 1 and q.closing.step_out_inspections_kept == 0


def test_a_strong_box_within_the_terminal_range_counts_while_locked_though_outside_the_anchors_cylinder(monkeypatch):
    """00891-cvZr5TUy5C5/000006 re-run, actions 259-292: locked, 0.94 m from the only toilet in the room, the toilet
    whole and centred in twenty frames, every frame's centroid 0.41 m across the anchor's ray and 0.35 m below it
    (the anchor: the tank, read from afar through the doorway; the frame: the bowl, pitched down) -- 3.5 cm outside
    the 0.50 m cylinder; 'inspection from 0.9 m saw nothing', released. The benchmark counts any instance of the
    class within the terminal range: a strong box measured within a step of it is a sighting of the locked target."""
    p, ep, near = locked_at_two_metres(monkeypatch)                      # the anchor (2.0, 0, 0.88); the agent at (1.1, 0)
    low_right = [DetectionWire("chair", .9, (449, 344, 529, 424))]      # 0.41 m right of the ray, 0.35 m below it, at 0.94 m
    p.detector.detect = lambda rgb: low_right
    p.plan(replace(near, depth_m=np.full(near.depth_m.shape, 0.94, np.float32)))
    assert p.closing.last_seen == 2 and p.closing.terminal_resightings == 1, "counted: inside the terminal range"
    assert p.closing.depth_associations == 0 and p.closing.active and p.closing.locked and p.closing.phase == "INSPECT"
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (280, 344, 360, 424))]        # faced: centred, still low
    command = p.plan(replace(near, step=3, depth_m=np.full(near.depth_m.shape, 0.94, np.float32)))
    assert command.stop and command.info["reason"] == "fresh terminal target confirmation"
    assert p.closing.diagnostics()["terminal_resightings"] == 1
    # The same frame, the exemption off: dropped as another object, as before.
    q, ep2, near2 = locked_at_two_metres(monkeypatch, terminal_resighting=False)
    q.detector.detect = lambda rgb: low_right
    q.plan(replace(near2, depth_m=np.full(near2.depth_m.shape, 0.94, np.float32)))
    assert q.closing.last_seen == 1 and q.closing.terminal_resightings == 0
    # ... and a box of the class 1.6 m off is not the locked target's sighting merely for being strong.
    r, ep3, near3 = locked_at_two_metres(monkeypatch)
    r.detector.detect = lambda rgb: [DetectionWire("chair", .9, (449, 344, 529, 424))]
    r.plan(replace(near3, depth_m=np.full(near3.depth_m.shape, 1.6, np.float32)))
    assert r.closing.last_seen == 1 and r.closing.terminal_resightings == 0


def low_target_locked(monkeypatch, **closing):
    """A toilet-high target locked two metres ahead: rows 300-400 of the frame at 2 m put its centroid 0.31 m up
    (supported points 0.18-0.44 m), on an empty map."""
    p, ep = setup_policy(target_closing=closing) if closing else setup_policy()
    freeze_global(monkeypatch, p)
    world = OccupancyGrid2D(np.zeros((200, 200), np.int8), OccupancyGrid2DParams(.1, -10, -10))
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (280, 300, 360, 400))]
    p.plan(observation(ep, 0, depth=2))
    p.plan(observation(ep, 1, depth=2))
    assert p.closing.locked and abs(p.closing.xyz[0] - 2.0) < 0.1 and 0.25 < p.closing.xyz[2] < 0.37
    assert p.closing.lowest_m < 0.25 and 0.40 < p.closing.top_m < 0.50
    return p, ep


def floor_cut_frame(ep, step, bottom, near_rows_from=372):
    """From 1.1 m: a box reaching the lower edge whose depth patch is the object's UPPER part at 1.37 m (0.42-0.80 m
    up) with the nearer, lower part (0.6 m, under the patch) filling the frame's bottom rows -- a tank over a bowl."""
    frame = replace(observation(ep, step, depth=1.37), pose=AgentPose(1.1, 0, 0, 0))
    frame.depth_m[near_rows_from:, :] = 0.6
    return frame, [DetectionWire("chair", .9, (250, 190, 390, bottom))]


def test_a_box_cut_by_the_frames_lower_edge_reads_its_terminal_range_from_the_memory_and_stops(monkeypatch):
    """The Darden toilet at 0.89 m: the fresh box's near edge was the TANK's, 1.35 m; the standoff the approach had
    reached was measured from the bowl's memory. Arrived by the memory, out of range by the measurement, released."""
    p, ep = low_target_locked(monkeypatch)
    frame, boxes = floor_cut_frame(ep, 2, bottom=480)
    p.detector.detect = lambda rgb: boxes
    before = p.closing.xyz
    command = p.plan(frame)
    assert p.closing.last_seen == 2 and p.closing.depth_associations == 1, "the tank is the toilet: +0.47 m along the ray"
    assert p.closing.visible_floor_m > p.closing.lowest_m + 0.05, "the part in view stands above what the lock has seen"
    assert p.closing.xyz == before and p.closing.floor_cut_frames == 1, "a sighting of the upper part does not move the memory"
    assert command.stop and p.closing.phase == "STOP" and command.info["reason"] == "fresh terminal target confirmation"
    assert command.info["floor_cut"] is True and command.info["measured_m"] <= 1.05
    assert command.info["measured_m"] == pytest.approx(math.dist((1.1, 0), p.closing.xyz[:2]), abs=1e-6)
    assert p.closing.observed_near_m > 1.3, "... while the visible near edge still said 'too far'"
    assert p.closing.floor_cut_measurements >= 1


def test_the_same_box_whole_in_the_frame_keeps_the_visible_near_edge_as_its_range(monkeypatch):
    """A box that ends above the lower margin hides nothing: the near edge of what is in view is the near edge,
    and the frame is fused into the memory like any other."""
    p, ep = low_target_locked(monkeypatch)
    frame, boxes = floor_cut_frame(ep, 2, bottom=460)
    p.detector.detect = lambda rgb: boxes
    before = p.closing.xyz
    command = p.plan(frame)
    assert p.closing.last_seen == 2 and not command.stop
    assert p.closing.xyz != before and p.closing.floor_cut_frames == 0, "fused: the memory moved toward the new centroid"
    assert p.closing.observed_near_m > 1.3 and p.closing.floor_cut_measurements == 0
    assert p.closing.phase in ("CLOSE", "CLOSE_OCCLUDED")
    off, ep2 = low_target_locked(monkeypatch, floor_cut_terminal=False)
    frame, boxes = floor_cut_frame(ep2, 2, bottom=480)
    off.detector.detect = lambda rgb: boxes
    assert not off.plan(frame).stop, "the switch restores the former measurement"
    with pytest.raises(ValueError):
        TargetClosingSettings(floor_cut_terminal="yes")


def test_a_low_target_under_the_frame_is_stopped_on_from_the_memory_only_without_look_actions(monkeypatch):
    """Wiconisco/000031: the 0.47 m toilet from 0.9 m shows under 40 px of its rim, the detector read 0.12-0.18,
    the yaw sweep saw 'nothing in any view' and the lock was released with the agent inside the success region.
    No LOOK_DOWN exists in this protocol; the geometry says the camera cannot show the target from here."""
    p, ep = low_target_locked(monkeypatch)
    p.detector.detect = lambda rgb: []
    gone = replace(observation(ep, 2, depth=1.6), pose=AgentPose(1.1, 0, 0, 0))     # 0.9 m from the memory
    below = p.closing._below_the_frame(gone, 0.9)
    assert below is not None and 0 < below < 0.15 * 480, "its top, 0.44 m up, would show under 72 px from 0.9 m"
    command = p.plan(gone)
    assert command.stop and p.closing.phase == "STOP" and p.closing.blind_cone_stops == 1
    assert command.info["reason"].startswith("target below the camera's field of view") and "1 action(s) ago" in command.info["reason"]
    assert command.info["below_frame_px"] == pytest.approx(below, abs=0.1)
    # The same geometry with the LOOK pair: the pitch controller's business, not this rule's.
    tilted, original = setup_policy()
    ep_tilt = tilt_episode(tilted, original)
    freeze_global(monkeypatch, tilted)
    world = OccupancyGrid2D(np.zeros((200, 200), np.int8), OccupancyGrid2DParams(.1, -10, -10))
    monkeypatch.setitem(tilted.mapping.__dict__, "update", lambda *a, **kw: world)
    tilted.detector.detect = lambda rgb: [DetectionWire("chair", .9, (280, 300, 360, 400))]
    tilted.plan(observation(ep_tilt, 0, depth=2))
    tilted.plan(observation(ep_tilt, 1, depth=2))
    assert tilted.closing.locked
    tilted.detector.detect = lambda rgb: []
    gone_tilt = replace(observation(ep_tilt, 2, depth=1.6), pose=AgentPose(1.1, 0, 0, 0))
    assert tilted.closing._below_the_frame(gone_tilt, 0.9) is None
    command = tilted.plan(gone_tilt)
    assert not command.stop and tilted.closing.blind_cone_stops == 0
    assert command.camera_pitch is not None and command.camera_pitch > 0, "with LOOK actions the inspection looks down"


def test_the_below_the_frame_stop_needs_a_recent_sighting_an_in_range_memory_and_a_target_in_the_horizontal_field(monkeypatch):
    p, ep = low_target_locked(monkeypatch)
    p.detector.detect = lambda rgb: []
    gone = replace(observation(ep, 2, depth=1.6), pose=AgentPose(1.1, 0, 0, 0))
    assert p.closing._below_the_frame(replace(gone, pose=AgentPose(1.1, 0, 0, math.radians(60))), 0.9) is None, (
        "a target 60 degrees off the heading is a yaw matter")
    assert p.closing._below_the_frame(gone, 2.0) is None, "from 2 m the whole object is in the frame"
    stale = replace(gone, step=1 + p.settings.target_closing.blind_cone_max_missing + 1)
    command = p.plan(stale)
    assert not command.stop and p.closing.blind_cone_stops == 0, "seen too long ago: the sweep, as before"
    off, ep2 = low_target_locked(monkeypatch, blind_cone_stop=False)
    off.detector.detect = lambda rgb: []
    assert not off.plan(replace(observation(ep2, 2, depth=1.6), pose=AgentPose(1.1, 0, 0, 0))).stop
    assert off.closing.blind_cone_stops == 0
    for kwargs in ({"blind_cone_stop": 1}, {"blind_cone_max_missing": 0}, {"blind_cone_min_fraction": 1.0}):
        with pytest.raises(ValueError):
            TargetClosingSettings(**kwargs)

# -- the image-space pitch servo and the whole-box, confident STOP (2026-10-11) ---------------------------------
def low_target_locked_with_tilt(monkeypatch, **closing):
    """``low_target_locked`` under the multi-floor action spec (the LOOK pair, pitch limits -30 / +60)."""
    p, original = setup_policy(target_closing=closing) if closing else setup_policy()
    ep = tilt_episode(p, original)
    freeze_global(monkeypatch, p)
    world = OccupancyGrid2D(np.zeros((200, 200), np.int8), OccupancyGrid2DParams(.1, -10, -10))
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (280, 300, 360, 400))]
    p.plan(observation(ep, 0, depth=2))
    p.plan(observation(ep, 1, depth=2))
    assert p.closing.locked and 0.25 < p.closing.xyz[2] < 0.37
    return p, ep
def test_the_approach_pitch_inside_the_servo_band_is_the_boxs_not_the_memorys(monkeypatch):
    """Within 1.5 m with a fresh box the image-space servo has the camera. A box in the lower region of the frame
    is looked DOWN at; a box in the centre band leaves the camera level even where the geometric controller
    would force a tilt (the memory 0.24 m below the camera -- outside ``elevation_band_m`` -- inside
    ``look_down_distance_m``) -- the two would otherwise hunt. Without a fresh box the geometry decides as before."""
    def locked(**closing):
        p, original = setup_policy(target_closing=closing) if closing else setup_policy()
        ep = tilt_episode(p, original)
        freeze_global(monkeypatch, p)
        world = OccupancyGrid2D(np.zeros((200, 200), np.int8), OccupancyGrid2DParams(.1, -10, -10))
        monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
        p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (280, 240, 360, 330))]      # 0.24 m under the camera at 2 m
        p.plan(observation(ep, 0, depth=2))
        p.plan(observation(ep, 1, depth=2))
        assert p.closing.locked and 0.60 < p.closing.xyz[2] < 0.72
        return p, ep
    p, ep = locked()
    tilt = ep.action_spec.tilt_angle_rad
    # 1.4 m from the memory: the box of a low object sits in the lower quarter of the frame.
    low = replace(observation(ep, 2, depth=1.4), pose=AgentPose(0.6, 0, 0, 0))
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (280, 380, 360, 450))]
    command = p.plan(low)
    assert p.closing.phase == "CLOSE" and command.camera_pitch == pytest.approx(tilt)
    # Read on the frame the step will produce: already the lower region now, cut by the lower edge after it.
    assert p.closing.bbox_pitch_corrections == 1 and p.closing.last_fix.region in ("lower", "cut_bottom")
    assert p.closing.diagnostics()["bbox_region"] == p.closing.last_fix.region and p.closing.diagnostics()["bbox_pitch_steps"] == 1
    # The same memory, the box drawn in the centre band: the geometry alone would say LOOK_DOWN ...
    assert p.closing._pitch(low, 1.15) == pytest.approx(tilt), "the geometric controller forces one tilt here"
    centred = replace(observation(ep, 3, depth=1.4), pose=AgentPose(0.6, 0, 0, 0))
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (280, 200, 360, 280))]
    command = p.plan(centred)
    assert p.closing.last_seen == 3, "the centred box projects 0.24 m above the memory: a re-sighting"
    assert p.closing.phase == "CLOSE" and command.camera_pitch == pytest.approx(0.0), "... but the box is centred: the camera stays"
    assert p.closing.bbox_pitch_corrections == 1 and p.closing.last_fix.region == "centre"
    # No fresh box: the geometry's prediction, as before.
    p.detector.detect = lambda rgb: []
    occluded = replace(observation(ep, 4, depth=1.4), pose=AgentPose(0.6, 0, 0, 0))
    command = p.plan(occluded)
    assert p.closing.phase == "CLOSE_OCCLUDED" and command.camera_pitch == pytest.approx(tilt)
    # The servo switched off: the geometric controller alone decides, and the servo's counter never moves.
    off, ep_off = locked(bbox_pitch=False)
    off.detector.detect = lambda rgb: [DetectionWire("chair", .9, (280, 380, 360, 450))]
    command = off.plan(replace(observation(ep_off, 2, depth=1.4), pose=AgentPose(0.6, 0, 0, 0)))
    assert off.closing.last_seen == 2 and command.camera_pitch == pytest.approx(tilt)
    assert off.closing.bbox_pitch_corrections == 0 and off.closing.last_fix is None


def test_the_geometric_pitch_keeps_the_present_step_when_the_wanted_angle_sits_at_half_a_step(monkeypatch):
    """Darden/000034 (2026-10-14): a 0.39 m toilet 2.19 m away, the camera 0.9 m up -- 15.0 degrees down wanted
    against a 30-degree step. Rounding gave 0 on one frame and 30 on the next as the memory's height moved by
    millimetres, and nine LOOK_DOWN / LOOK_UP actions were spent without a step."""
    p, original = setup_policy()
    ep = tilt_episode(p, original)
    tilt = ep.action_spec.tilt_angle_rad
    camera_z = ep.camera.height_m                                   # the pose's z is 0 in this fixture
    ahead = 1.94
    half = camera_z - ahead * math.tan(0.5 * tilt)                 # the height at which exactly half a step is wanted
    level = replace(observation(ep, 0), pose=AgentPose(0, 0, 0, 0, camera_pitch=0.0))
    down = replace(observation(ep, 0), pose=AgentPose(0, 0, 0, 0, camera_pitch=tilt))
    for dz in (-0.005, 0.0, 0.005):                                # the memory flickers about the boundary
        p.closing.xyz = (ahead, 0.0, half + dz)
        assert p.closing._pitch(level, ahead) == pytest.approx(0.0), "level camera: stays level"
        assert p.closing._pitch(down, ahead) == pytest.approx(tilt), "camera a step down: stays a step down"
    # A change wanted by more than the band still happens, in either direction.
    p.closing.xyz = (ahead, 0.0, camera_z - ahead * math.tan(math.radians(40)))      # 40 degrees down wanted
    assert p.closing._pitch(level, ahead) == pytest.approx(tilt)
    p.closing.xyz = (ahead, 0.0, camera_z)                                           # level wanted
    assert p.closing._pitch(down, ahead) == pytest.approx(0.0)
    # Without the band the old rounding is back, and the half-step case chatters with the frame.
    p.closing.settings = replace(p.closing.settings, pitch_hysteresis=0.0)
    p.closing.xyz = (ahead, 0.0, half - 0.005)
    assert p.closing._pitch(level, ahead) == pytest.approx(tilt)
    p.closing.xyz = (ahead, 0.0, half + 0.005)
    assert p.closing._pitch(down, ahead) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        replace(p.closing.settings, pitch_hysteresis=0.5)


def test_the_servo_predicts_the_step_and_looks_down_before_the_box_leaves_through_the_bottom(monkeypatch):
    """From 1.45 m a low box sits whole at rows 300-440; one 0.25 m step would cut it at the lower edge. The step
    carries LOOK_DOWN -- read off the predicted frame, not the memory."""
    p, ep = low_target_locked_with_tilt(monkeypatch)
    tilt = ep.action_spec.tilt_angle_rad
    frame = replace(observation(ep, 2, depth=1.45), pose=AgentPose(0.55, 0, 0, 0))
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (280, 300, 360, 440))]
    command = p.plan(frame)
    assert p.closing.phase == "CLOSE" and command.camera_pitch == pytest.approx(tilt)
    assert p.closing.last_fix.region == "cut_bottom" and "after the step" in p.closing.last_fix.reason
def test_the_terminal_stop_centres_a_cut_box_with_one_tilt_and_stops_on_the_whole_box(monkeypatch):
    """A fresh in-range box cut by the lower edge: one LOOK_DOWN, then the STOP on the whole box the next frame
    (``stop_centring_tilts`` 1, the STOP's ``bbox_region`` centre). The tilt is spent once per inspection, and
    ``stop_centring=False`` restores the STOP at whatever pitch the box came."""
    p, ep = low_target_locked_with_tilt(monkeypatch)
    tilt = ep.action_spec.tilt_angle_rad
    near = replace(observation(ep, 2, depth=0.9), pose=AgentPose(1.1, 0, 0, 0))
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (250, 300, 390, 480))]
    command = p.plan(near)
    assert not command.stop and p.closing.phase == "INSPECT" and p.closing.stop_centring_tilts == 1
    assert command.camera_pitch == pytest.approx(tilt) and command.final_yaw == pytest.approx(0.0)
    assert "one centring tilt before the terminal STOP" in command.info["reason"] and command.info["bbox_region"] == "cut_bottom"
    assert DiscreteActionConverter(ep.action_spec).step(near.pose, command).action == DiscreteAction.LOOK_DOWN
    pitched = replace(observation(ep, 3, depth=0.9), pose=AgentPose(1.1, 0, 0, 0, camera_pitch=tilt))
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (250, 150, 390, 330))]
    command = p.plan(pitched)
    assert command.stop and command.info["reason"] == "fresh terminal target confirmation"
    assert command.info["bbox_region"] == "centre" and command.info["confidence"] == pytest.approx(0.9)
    assert command.info["depth_valid"] is True and command.info["measured_m"] is not None
    assert p.closing.stop_centring_tilts == 1
    off, ep_off = low_target_locked_with_tilt(monkeypatch, stop_centring=False)
    off.detector.detect = lambda rgb: [DetectionWire("chair", .9, (250, 300, 390, 480))]
    command = off.plan(replace(observation(ep_off, 2, depth=0.9), pose=AgentPose(1.1, 0, 0, 0)))
    assert command.stop and off.closing.stop_centring_tilts == 0
def test_the_centring_tilt_is_spent_once_and_a_still_cut_box_stops_the_next_frame(monkeypatch):
    """If the box is still cut after the one centring tilt (a taller object than predicted), the STOP is not
    deferred again: the tilt is once per inspection."""
    p, ep = low_target_locked_with_tilt(monkeypatch)
    tilt = ep.action_spec.tilt_angle_rad
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (250, 300, 390, 480))]
    first = p.plan(replace(observation(ep, 2, depth=0.9), pose=AgentPose(1.1, 0, 0, 0)))
    assert not first.stop and p.closing.stop_centring_tilts == 1
    second = p.plan(replace(observation(ep, 3, depth=0.9), pose=AgentPose(1.1, 0, 0, 0, camera_pitch=tilt)))
    assert second.stop and second.info["reason"] == "fresh terminal target confirmation" and p.closing.stop_centring_tilts == 1
def test_a_fresh_in_range_box_under_stop_confidence_is_held_for_a_bounded_number_of_frames(monkeypatch):
    """Detect high, associate low, STOP high: a 0.40 re-sighting of the locked target at terminal range does not
    end the episode on its own. The closing takes the frame that keeps the box whole for two frames
    (``weak_stop_max_holds``), then STOPs on the evidence there is; a 0.9 box STOPs at once."""
    p, ep = low_target_locked_with_tilt(monkeypatch)
    tilt = ep.action_spec.tilt_angle_rad
    weak = lambda rgb: [DetectionWire("chair", .4, (250, 150, 390, 330))]      # whole and centred: nothing to re-frame
    p.detector.detect = weak
    first = p.plan(replace(observation(ep, 2, depth=0.9), pose=AgentPose(1.1, 0, 0, 0, camera_pitch=tilt)))
    assert not first.stop and p.closing.weak_stop_holds == 1 and "under stop_confidence" in first.info["reason"]
    assert first.info["confidence"] == pytest.approx(0.4) and first.info.get("verify_step")
    second = p.plan(replace(observation(ep, 3, depth=0.9), pose=AgentPose(1.1, 0, 0, 0, camera_pitch=tilt)))
    assert not second.stop and p.closing.weak_stop_holds == 2
    third = p.plan(replace(observation(ep, 4, depth=0.9), pose=AgentPose(1.1, 0, 0, 0, camera_pitch=tilt)))
    assert third.stop and third.info["reason"] == "fresh terminal target confirmation" and p.closing.weak_stop_holds == 2
    strong, ep2 = low_target_locked_with_tilt(monkeypatch)
    strong.detector.detect = lambda rgb: [DetectionWire("chair", .9, (250, 150, 390, 330))]
    command = strong.plan(replace(observation(ep2, 2, depth=0.9), pose=AgentPose(1.1, 0, 0, 0, camera_pitch=tilt)))
    assert command.stop and strong.closing.weak_stop_holds == 0
    with pytest.raises(ValueError):
        TargetClosingSettings(stop_confidence=0.2)                           # under track_confidence
    for kwargs in ({"weak_stop_max_holds": -1}, {"bbox_pitch": 1}, {"bbox_pitch_region": 0.5},
                   {"bbox_pitch_distance_m": 0.0}, {"stop_centring": "yes"}):
        with pytest.raises(ValueError):
            TargetClosingSettings(**kwargs)
def test_without_look_actions_the_servo_has_no_say_and_a_weak_box_with_no_frame_to_keep_it_stops_at_once(monkeypatch):
    """The published Gibson protocol: no LOOK pair, so neither the servo nor the centring tilt exist; the fresh
    bottom-cut toilet frame STOPs exactly as the floor-cut rule says. A weak box that no TURN keeps whole is
    not held either -- there is no better frame to wait for."""
    p, ep = low_target_locked(monkeypatch)
    assert not ep.action_spec.has_camera_tilt
    frame, boxes = floor_cut_frame(ep, 2, bottom=480)
    p.detector.detect = lambda rgb: boxes
    command = p.plan(frame)
    assert command.stop and command.info["reason"] == "fresh terminal target confirmation"
    assert p.closing.last_fix is None and p.closing.stop_centring_tilts == 0 and p.closing.bbox_pitch_corrections == 0
    q, ep2 = low_target_locked(monkeypatch)
    frame, _ = floor_cut_frame(ep2, 2, bottom=480)
    q.detector.detect = lambda rgb: [DetectionWire("chair", .4, (0, 190, 640, 480))]          # fills the frame: no turn keeps it
    command = q.plan(frame)
    assert command.stop and q.closing.weak_stop_holds == 0 and command.info["confidence"] == pytest.approx(0.4)
# -- an arrived standoff is terminal (Collierville/000194 and /000043, 2026-10-11) ---------------------------------
def arrived_at_a_kept_standoff(monkeypatch, **closing):
    """A chair locked two metres ahead (standoff goal at x = 1.35); the memory then refined to 2.3 m -- the goal,
    0.95 m from it, is kept -- and the agent stands at (1.15, 0): 0.20 m from the goal (inside the executor's
    0.25 m arrival tolerance) and 1.15 m from the memory, beyond ``terminal_distance_m``."""
    from sparx_agency.core.mapping.tracking.target_memory_3d import TargetMemory3D
    p, ep, _ = locked_at_two_metres(monkeypatch, **closing) if closing else locked_at_two_metres(monkeypatch)
    goal = p.closing.path.goal_xyz
    assert goal is not None and abs(goal[0] - 1.35) < 0.05
    s = p.settings.target_closing
    p.closing.memory = TargetMemory3D((2.3, 0.0, 0.88), 2.3, 1, s.memory_noise_floor_m, s.memory_noise_per_m)
    p.closing.xyz = p.closing.memory.xyz
    p.detector.detect = lambda rgb: []
    return p, ep, goal
def test_an_arrived_standoff_begins_the_inspection_instead_of_spinning_on_the_idle_result(monkeypatch):
    """Collierville/000194: at a kept standoff 1.15 m from the memory the route was walked, the executor said
    'arrived', and the headless agent turned left twenty times until the stall clock released the lock with the
    television in front of it. The arrival is read with the route memory's own rule the action the route completes,
    and the inspection begins from the standoff: no idle turn, no 'stalled' release."""
    p, ep, goal = arrived_at_a_kept_standoff(monkeypatch)
    at_standoff = replace(observation(ep, 2, depth=1.6), pose=AgentPose(1.15, 0, 0, 0))
    command = p.plan(at_standoff)
    assert p.closing.path.kept == 1 and p.closing.path.goal_xyz == goal, "the refined memory kept the standoff"
    assert p.closing.path.arrived and p.closing.path.arrivals == 1, "the route to it is walked"
    assert p.closing.phase == "INSPECT" and not command.waypoints and not command.stop, "the inspection, not the route"
    assert p.closing.diagnostics()["standoff_arrived"] is True and p.closing.stall_releases == 0
    for step in range(3, 8):
        command = p.plan(replace(observation(ep, step, depth=1.6), pose=AgentPose(1.15, 0, 0, 0)))
        assert p.closing.phase == "INSPECT" and not command.stop and p.closing.active, "the sweep, not a release"
    assert p.closing.stall_releases == 0 and len(p.closing.close_trail) <= 1, (
        "the stall clock never ran at the standoff (the one entry is the fixture's own CLOSE step)")
def test_an_arrived_standoff_lets_the_approach_history_stop_within_the_arrival_tolerance(monkeypatch):
    """The memory STOP of a tracked target measured ``terminal + range_tolerance`` from the memory; from an
    arrived standoff the executor's ``goal_tolerance_m`` is part of where the agent stands, so 1.15 m completes
    the trajectory where 1.05 m did not -- the agent of Collierville/000194 stood inside the success region."""
    p, ep, goal = arrived_at_a_kept_standoff(monkeypatch, approach_history_m=0.5, approach_history_closed_m=0.5)
    command = None
    for step in range(2, 7):
        command = p.plan(replace(observation(ep, step, depth=1.6), pose=AgentPose(1.15, 0, 0, 0)))
        assert p.closing._history_qualifies(), "1.15 m walked, 0.85 m closed (recorded by the first frame here)"
        if command.stop:
            break
    assert command.stop and command.info["standoff_reached"] is True and p.closing.history_stops == 1
    assert "the standoff is reached" in command.info["reason"] and command.info["range_m"] == pytest.approx(1.15, abs=0.02)
    # The same frames without the arrival: 1.15 m is beyond the memory STOP's reach, as before.
    q, ep2, _ = arrived_at_a_kept_standoff(monkeypatch, approach_history_m=0.5, approach_history_closed_m=0.5)
    q.closing.path.drop()
    monkeypatch.setattr(q.closing.path, "command", lambda *a, **kw: None)          # no standoff at all: the pathless wait
    monkeypatch.setattr(q.camera_control, "begin_inspection", lambda *a, **kw: False)
    for step in range(2, 7):
        command = q.plan(replace(observation(ep2, step, depth=1.6), pose=AgentPose(1.15, 0, 0, 0)))
    assert not command.stop and q.closing.history_stops == 0
def test_a_fresh_range_still_too_far_from_an_arrived_standoff_drops_it_for_a_closer_one(monkeypatch):
    """From the standoff the fresh box measures 1.6 m -- more than one forward step beyond the limit: the inspection
    resumes the approach -- and walking the arrived route again would arrive again, so the standoff is dropped and
    the next selection is a closer ring about the memory: a route with waypoints, not an idle turn."""
    p, ep, goal = arrived_at_a_kept_standoff(monkeypatch)
    p.plan(replace(observation(ep, 2, depth=1.8), pose=AgentPose(1.15, 0, 0, 0)))
    assert p.closing.phase == "INSPECT" and p.closing.path.arrived
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (280, 200, 360, 280))]       # the box, 1.6 m off: beyond a step
    command = p.plan(replace(observation(ep, 3, depth=1.6), pose=AgentPose(1.15, 0, 0, 0)))
    assert p.closing.inspection_resumptions == 1 and p.closing.path.dropped == 1 and not p.closing.path.arrived
    assert p.closing.path.goal_xyz is not None and p.closing.path.goal_xyz != goal, "a closer standoff was selected"
    assert math.dist(p.closing.path.goal_xyz[:2], p.closing.xyz[:2]) < math.dist(goal[:2], p.closing.xyz[:2])
    assert command.waypoints and p.closing.phase in ("CLOSE", "CLOSE_OCCLUDED"), "the approach walks on"
    assert p.closing.diagnostics()["standoff_dropped"] == 1


def test_an_arrived_standoff_with_the_fresh_range_under_a_step_out_is_the_inspections_not_the_routes(monkeypatch):
    """zsNo4HB9uLZ/000078, actions 83-106 (MP3D, ground-truth perception): the route to the standoff completed with
    the cushion fresh in view at 1.08 m -- a step beyond the 1.05 m limit, not in range -- and the arrived route's idle
    result was executed as a TURN, three times, until the box left the frame and the lock was released as 'no safe
    path to the target 1.1 m away'. An arrived standoff with the fresh range at most one forward step beyond the limit
    is the inspection's: faced within a turn, its step rule takes the one MOVE_FORWARD that puts the next frame in range,
    and that frame STOPs."""
    p, ep, goal = arrived_at_a_kept_standoff(monkeypatch)
    here = AgentPose(1.15, 0, 0, 0)
    converter = DiscreteActionConverter(ep.action_spec)
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (280, 200, 360, 280))]       # centred, 1.2 m off
    command = p.plan(replace(observation(ep, 2, depth=1.2), pose=here))
    assert p.closing.path.arrived and p.closing.arrived_step_out_inspections == 1, "the arrival handed the action to the inspection"
    assert p.closing.inspection_started is not None and p.closing.inspection_resumptions == 0 and p.closing.path.dropped == 0
    assert command.waypoints and "one step" in command.info["inspect_step"], "the step rule, not a route or an idle turn"
    assert converter.step(here, command).action == DiscreteAction.MOVE_FORWARD
    stepped = AgentPose(1.40, 0, 0, 0)
    command = p.plan(replace(observation(ep, 3, depth=0.95), pose=stepped))
    assert p.closing.phase == "STOP", "the next frame, in range, is terminal"
    # Over the resumption cap the inspection runs to its own verdict instead of looping INSPECT / CLOSE.
    q, ep2, _ = arrived_at_a_kept_standoff(monkeypatch, max_inspection_resumptions=0)
    q.plan(replace(observation(ep2, 2, depth=1.8), pose=here))
    assert q.closing.phase == "INSPECT"
    q.detector.detect = lambda rgb: [DetectionWire("chair", .9, (280, 200, 360, 280))]
    q.plan(replace(observation(ep2, 3, depth=1.6), pose=here))
    assert q.closing.inspection_resumptions == 0 and q.closing.resumption_cap_hits == 1 and q.closing.path.dropped == 0
    assert q.closing.inspection_started is not None, "still the inspection"
    with pytest.raises(ValueError):
        TargetClosingSettings(max_inspection_resumptions=-1)


def test_the_resighting_is_the_projection_nearest_the_memory_not_the_first_box_of_the_class():
    """Several instances of the class in one frame at one confidence (the ground-truth detector): the re-sighting
    is the box whose projection lies nearest the 3-D memory -- not whichever the detector listed first
    (zsNo4HB9uLZ/000078: the range measured on the neighbouring cushion, the centring turns chasing it)."""
    p, ep = setup_policy()
    p.plan(observation(ep, 0, depth=3.5))                               # the anchor 3.5 m ahead, centred
    assert p.closing.active and p.closing.xyz is not None
    centred = DetectionWire("chair", 1.0, (280, 200, 360, 280))         # the candidate itself
    neighbour = DetectionWire("chair", 1.0, (330, 200, 410, 280))       # 50 px right: about 0.4 m off, still associated
    p.detector.detect = lambda rgb: [neighbour, centred]                # the neighbour listed first
    p.plan(observation(ep, 1, depth=3.4))
    assert p.closing.box == centred.xyxy and p.closing.resighting_reselections == 1
    assert p.closing.locked and p.closing.count == 2


# -- the toilet re-run of 2026-10-13: four ways a seen target was not locked or not STOPped on (2026-10-14) ----
def test_a_resighting_of_the_active_candidate_counts_past_the_rejection_memory():
    """Markleeville/000188, actions 34-45: a takeover begun on a 0.84 override past an 'unverified' memory had
    every 0.60-0.79 re-sighting of the same toilet dropped BY that memory, and the consecutive count never
    reached two. The memory judges whether a takeover may start, not whether the one in force counts its frame."""
    p, ep = setup_policy(target_closing={"max_verify_steps": 2, "release_cooldown_actions": 10})
    p.plan(observation(ep, 0, depth=3.5))
    p.detector.detect = lambda rgb: []
    p.plan(observation(ep, 1, depth=3.5))
    p.plan(observation(ep, 2, depth=3.5))
    assert not p.closing.active and p.closing.last_release == "unverified"
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (280, 200, 360, 280))]
    p.plan(observation(ep, 3, depth=3.5))
    assert p.closing.active and p.closing.overrides == 1 and p.closing.count == 1
    p.detector.detect = lambda rgb: [DetectionWire("chair", .7, (280, 200, 360, 280))]     # the same spot, under the override
    p.plan(observation(ep, 4, depth=3.5))
    assert p.closing.locked and p.closing.count == 2
    assert p.closing.resighting_exemptions == 1 and p.episode_info()["target_closing"]["resighting_exemptions"] == 1


def test_a_depthless_box_on_the_candidates_bearing_is_approached_and_carries_the_chain():
    """Markleeville/000188, actions 20-31: the toilet at 5 m read 0.62 with depth at the frame's edge and 0.49
    without depth once centred; the sweep turned away from the centred frame every other action, twice through
    the budget. A box of the class on the anchor's bearing without a usable depth is the candidate in view:
    face it, step toward it, carry the chain across the frame, and do not count the step against the clock."""
    p, ep = setup_policy()
    p.plan(observation(ep, 0, depth=3.5))                               # the anchor 3.5 m ahead, count 1
    assert p.closing.active and p.closing.count == 1
    started = p.closing.started
    glimpse = p.plan(observation(ep, 1, depth=float("nan")))            # the same box, no usable depth
    assert glimpse.info.get("verify_step") == "towards the glimpsed candidate" and glimpse.waypoints
    assert glimpse.info["target_visible"] is True and glimpse.info["target_measured"] is False
    assert p.closing.count == 1 and p.closing.glimpse_steps == 1 and p.closing.started == started + 1
    assert DiscreteActionConverter(ep.action_spec).step(AgentPose(0, 0, 0, 0), glimpse).action == DiscreteAction.MOVE_FORWARD
    p.plan(observation(ep, 2, depth=3.25))                              # measured again: the second consecutive frame
    assert p.closing.locked and p.closing.count == 2 and p.closing.verify_pauses == 1
    # A box of the class elsewhere in the frame, without depth, is not a glimpse of this candidate.
    q, _ = setup_policy()
    q.plan(observation(ep, 0, depth=3.5))
    q.detector.detect = lambda rgb: [DetectionWire("chair", .9, (20, 200, 100, 280))]    # 34 degrees off the bearing
    sweep = q.plan(observation(ep, 1, depth=float("nan")))
    assert sweep.info["target_visible"] is False and q.closing.count == 0 and q.closing.glimpse_steps == 0
    with pytest.raises(ValueError):
        TargetClosingSettings(max_verify_approach_steps=-1)


def test_the_inspection_steps_when_the_fresh_range_is_a_step_beyond_the_limit_and_does_not_oscillate(monkeypatch):
    """Wiconisco/000193, actions 476-499: the toilet's near edge at 1.0505 m against the 1.05 m limit, its box
    16-17 degrees off the centre on alternating sides, and twenty-four TURN_LEFT/TURN_RIGHT at the step limit.
    A turn back that would undo the last turn is the dead band, not a correction; and a fresh range one step
    out, faced within a turn, is one MOVE_FORWARD from the STOP."""
    p, ep, goal = arrived_at_a_kept_standoff(monkeypatch)
    here = AgentPose(1.15, 0, 0, 0)
    k = ep.camera.intrinsics
    right = int(k.cx + k.fx * math.tan(math.radians(17)))             # 17 degrees right of the centre
    left = int(k.cx - k.fx * math.tan(math.radians(17)))
    boxes = {"right": [DetectionWire("chair", .9, (right - 40, 200, right + 40, 280))],
             "left": [DetectionWire("chair", .9, (left - 40, 200, left + 40, 280))]}

    def frame(step, depth, side=None):
        p.detector.detect = lambda rgb: boxes[side] if side else []
        return replace(observation(ep, step, depth=depth), pose=here)
    converter = DiscreteActionConverter(ep.action_spec)
    p.plan(frame(2, 1.6))
    assert p.closing.phase == "INSPECT", "the arrived standoff: the inspection begins"
    # In range, 17 degrees right: the centring turn.
    turning = p.plan(frame(3, 0.97, "right"))
    assert not turning.stop and turning.waypoints == () and converter.step(here, turning).action == DiscreteAction.TURN_RIGHT
    # A step out of range, 17 degrees LEFT: a turn back would recreate the frame before (the dead band), and the
    # range says one step -- not another turn.
    stepping = p.plan(frame(4, 1.10, "left"))
    assert not stepping.stop and stepping.waypoints and "one step" in stepping.info["inspect_step"]
    assert p.closing.dead_band_alignments == 1 and p.closing.inspection_steps == 1
    assert converter.step(here, stepping).action == DiscreteAction.MOVE_FORWARD
    assert p.closing.inspection_started is not None and p.closing.inspection_resumptions == 0, "still the inspection"
    # In range, 17 degrees right again (the chain of turns broke at the step): a turn ...
    turning = p.plan(frame(5, 0.97, "right"))
    assert not turning.stop and converter.step(here, turning).action == DiscreteAction.TURN_RIGHT
    # ... and 17 degrees left, in range: aligned by the dead band, the STOP.
    stopping = p.plan(frame(6, 0.97, "left"))
    assert stopping.stop and p.closing.dead_band_alignments == 2
    assert p.episode_info()["target_closing"]["dead_band_alignments"] == 2
    with pytest.raises(ValueError):
        TargetClosingSettings(inspection_max_steps=-1)


def crosses_unobserved(world, waypoints):
    """Whether any leg of a route passes over a cell the map has not observed."""
    for (x0, y0), (x1, y1) in zip(waypoints, waypoints[1:]):
        samples = max(2, int(math.dist((x0, y0), (x1, y1)) / (0.5 * world.resolution)) + 1)
        for t in np.linspace(0.0, 1.0, samples):
            if world.is_unknown(*world.world_to_grid(x0 + t * (x1 - x0), y0 + t * (y1 - y0))):
                return True
    return False


def test_a_locked_target_beyond_unobserved_floor_is_not_walked_to_until_the_floor_has_been_seen(monkeypatch):
    """Collierville/000023, action 375: the toilet locked at 2.8 m in plain view, the floor between the corridor
    and its doorway unknown (a level camera sees the floor from 1.4 m out). From 2026-10-14 to 2026-11-15 the ring
    was then planned THROUGH the unknown cells to a standoff the simulator's navmesh had vouched for. The agent
    uses no floor it has not observed: it waits where it stands, no route enters the band, and it walks in on the
    action the band has been seen."""
    p, ep = setup_policy()
    freeze_global(monkeypatch, p)
    # A band of unknown floor across the whole map between the agent (x=0) and the target (x=2).
    data = np.zeros((200, 200), np.int8)
    params = OccupancyGrid2DParams(.1, -10, -10)
    gx0, _ = OccupancyGrid2D(data, params).world_to_grid(0.6, 0.0)
    gx1, _ = OccupancyGrid2D(data, params).world_to_grid(1.3, 0.0)
    data[:, gx0:gx1] = -1
    world = OccupancyGrid2D(data, params)
    assert int((world.grid == world.values.unknown).sum()) == 200 * (gx1 - gx0)
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    p.plan(observation(ep, 0, depth=2))
    command = p.plan(observation(ep, 1, depth=2))
    assert p.closing.locked and abs(p.closing.xyz[0] - 2.0) < 0.1
    assert command.waypoints == () and p.closing.no_path_steps == 1 and p.closing.path.goal_xyz is None
    assert p.closing.nearest_routes == 0, "the floor on the agent's side ends too near to be a walk toward the target"
    # The floor beyond the band is observed and clear of everything; it is not JOINED to the agent on the map.
    floor = p.closing.standing_floor(observation(ep, 1, depth=2), world)
    assert floor.standable_at((1.6, 0.0)) and not floor.contains((1.6, 0.0)) and floor.contains((0.2, 0.0))
    assert not floor.reachable[:, gx0 - 1:].any(), "nothing on the band, beside it or beyond it"
    # The band seen (a look down, a step nearer): the standoff beyond it is standing floor now, and is walked to.
    seen = OccupancyGrid2D(np.zeros((200, 200), np.int8), params)
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: seen)
    walking = p.plan(observation(ep, 2, depth=2))
    assert walking.waypoints and p.closing.phase in ("CLOSE", "CLOSE_OCCLUDED") and p.closing.no_path_steps == 0
    assert p.closing.path.goal_xyz[0] > 1.0 and walking.waypoints[-1] == pytest.approx(p.closing.path.goal_xyz[:2])
    # The planner that crossed unknown floor and its settings are gone: an old config naming them is refused.
    assert not hasattr(p, "optimistic_planner") and "through_unknown_routes" not in p.episode_info()["target_closing"]
    for gone in ({"through_unknown": True}, {"through_unknown_cost": 8.0}):
        with pytest.raises(TypeError):
            TargetClosingSettings(**gone)
    with pytest.raises(ValueError):
        TargetClosingSettings(standing_snap_m=-0.1)


def wall_behind_the_target(front_seen=False):
    """The agent at x = 0 faces a target at x = 3.1 with a wall half a metre behind it (x = 3.7-3.9 for |y| < 2.2).

    The floor in front of the target and under it (x 1.6-3.65, |y| < 1.2) is not yet observed unless
    ``front_seen``; the room behind the wall is known floor, joined to the agent's side round the wall's ends --
    a long way round.
    """
    data = np.zeros((200, 200), np.int8)
    params = OccupancyGrid2DParams(.1, -10, -10)
    grid = OccupancyGrid2D(data, params)
    if not front_seen:
        ux0, uy0 = grid.world_to_grid(1.6, -1.2)
        ux1, uy1 = grid.world_to_grid(3.65, 1.2)
        data[uy0:uy1 + 1, ux0:ux1 + 1] = grid.values.unknown
    wx0, wy0 = grid.world_to_grid(3.75, -2.2)
    wx1, wy1 = grid.world_to_grid(3.85, 2.2)
    data[wy0:wy1 + 1, wx0:wx1 + 1] = grid.values.occupied
    return OccupancyGrid2D(data, params)


def walk_until(p, ep, converter, pose, step, box, done, limit=40):
    """Drive the closing until ``done(command, pose after it)``; returns ``(command, pose, next step, phases seen)``."""
    phases = []
    for step in range(step, step + limit):
        command, _, pose = drive(p, ep, converter, pose, step, box)
        phases.append(p.closing.phase)
        if done(command, pose):
            return command, pose, step + 1, phases
    raise AssertionError("never reached: phases %r" % phases)


@pytest.mark.parametrize("tilt", [False, True])
def test_floor_not_yet_seen_in_front_of_a_target_is_walked_up_to_and_looked_at_before_any_way_round(monkeypatch, tilt):
    """00891/000006 and /000027 (2026-11-05): the toilet seen through the bathroom doorway from 3 m, the doorway's
    floor still unknown, and the standoff ring's only known-floor route led to the point BEHIND the toilet -- in
    the next room, 7.5 m round the outside of the bathroom; the agent inspected a wall from 0.9 m and STOPped 6 m
    from the goal. The front arc was then planned through the unknown first. Since 2026-11-15 the agent walks on
    no floor it has not seen, so the order is the map's own: the detour is set aside, the agent walks up to the
    edge of the floor it has observed, looks (the footing sweep, where the protocol can tilt), and takes the front
    arc on the floor that shows. Only when nothing shows is the long way round walked -- and counted."""
    for front_shows in (True, False):
        box = [DetectionWire("chair", .9, (280, 200, 360, 280))]
        p, original = setup_policy()
        ep = tilt_episode(p, original) if tilt else original
        freeze_global(monkeypatch, p)
        state = {"world": wall_behind_the_target()}
        monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: state["world"])
        converter, pose = DiscreteActionConverter(ep.action_spec), AgentPose(0, 0, 0, 0)
        # The lock, and the first decision: no standoff -- the detour behind the wall is NOT taken -- and a walk
        # toward the target over the floor the agent has seen. (The fake detector's box stands three metres ahead
        # of wherever the agent is, so once the lock is taken the walk goes on from memory, without boxes.)
        command, pose, step, _ = walk_until(p, ep, converter, pose, 0, box, lambda c, _: p.closing.locked and c.waypoints)
        box = []
        assert p.closing.phase == "CLOSE_NEAREST" and p.closing.nearest_routes == 1
        assert p.closing.path.goal_xyz is None, "no standoff yet: nothing in front has floor, and the far side waits"
        assert p.closing.path.detours == 0 and p.closing.standoff_detours == 0 and p.closing.back_arc_standoffs == 0
        edge = p.closing.nearest_goal
        assert edge[0] < 3.7, "on the agent's side of the wall: the floor behind it is near the target too, and a detour away"
        assert math.dist(edge, (3.0, 0.0)) <= 3.0 - p.settings.target_closing.nearest_progress_m
        assert state["world"].is_free(*state["world"].world_to_grid(*edge)), "floor the agent has seen"
        assert not crosses_unobserved(state["world"], [(pose.x, pose.y)] + list(command.waypoints))
        if front_shows:
            # The walk (or the look from its end) maps the floor in front of the target: the front arc has floor.
            _, pose, step, _ = walk_until(p, ep, converter, pose, step, box, lambda c, at: math.dist((at.x, at.y), edge) < 0.6)
            state["world"] = wall_behind_the_target(front_seen=True)
            command, pose, step, _ = walk_until(p, ep, converter, pose, step, box, lambda c, _: p.closing.path.goal_xyz is not None)
            goal = p.closing.path.goal_xyz
            assert goal[0] < 3.7 and p.closing.path.far_side == 0, "a standoff in front of the wall, facing the target on the map"
            assert p.closing.path.detours == 0 and p.closing.back_arc_standoffs == 0 and p.closing.standoff_detours == 0
            assert p.episode_info()["target_closing"]["back_arc_standoffs"] == 0
            continue
        # Nothing shows (the map never changes): the walk ends at the edge, the floor round the feet is looked at
        # where the protocol can look down, and only then is the standoff behind the wall taken.
        command, pose, step, phases = walk_until(p, ep, converter, pose, step, box, lambda c, _: p.closing.path.goal_xyz is not None, limit=120)
        assert ("FOOTING" in phases) is tilt and p.closing.footing_sweeps == int(tilt), "the sweep comes before the way round"
        assert p.closing.path.far_side == 1 and p.closing.far_side_standoffs == 1
        assert p.closing.path.goal_xyz[0] > 3.9, "behind the wall: the only standing floor within reach of the target"
        assert not crosses_unobserved(state["world"], [(pose.x, pose.y)] + list(command.waypoints))
        assert p.episode_info()["target_closing"]["far_side_standoffs"] == 1


def test_a_standoff_on_a_detour_long_route_is_set_aside_and_taken_only_when_nothing_else_is_left(monkeypatch):
    """00891/000006 re-run (2026-11-05): the memory half a metre into the bathroom wall, the front-arc point at 60
    degrees landed in the wall and was moved to the floor of the room beyond -- a 6.6 m known-floor route for a
    target 3.4 m away, walked round the outside of the bathroom. A route longer than ``standoff_detour_factor``
    times the range plus the slack is not the ring's to take: it is set aside (``deferred``) and adopted once the
    closing has no walk toward the target and no sweep left; with the rule off the ring takes it as it comes."""
    def strip_world():
        # The agent at x = 0 faces the target at x = 2; a band of unknown floor x 0.6-1.3 for |y| < 3 lies between,
        # and known floor joins the two sides round the band's ends (a 7 m way round).
        data = np.zeros((200, 200), np.int8)
        params = OccupancyGrid2DParams(.1, -10, -10)
        grid = OccupancyGrid2D(data, params)
        x0, y0 = grid.world_to_grid(0.6, -3.0)
        x1, y1 = grid.world_to_grid(1.3, 3.0)
        data[y0:y1 + 1, x0:x1 + 1] = -1
        return OccupancyGrid2D(data, params)

    def length(command):
        return sum(math.dist(a, b) for a, b in zip(command.waypoints, command.waypoints[1:]))

    world = strip_world()
    p, ep = setup_policy()
    freeze_global(monkeypatch, p)
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    p.plan(observation(ep, 0, depth=2))
    command = p.plan(observation(ep, 1, depth=2))
    # The ring found the standoff beyond the band and its 7 m route, and did not take it; nothing nearer could be
    # walked to and this protocol cannot look down, so the closing took it on the same action -- as a detour.
    assert p.closing.locked and command.waypoints and length(command) > 6.0, "round the band, never through it"
    assert not crosses_unobserved(world, [(0.0, 0.0)] + list(command.waypoints))
    assert p.closing.path.detours == 1 and p.closing.standoff_detours == 1 and p.closing.nearest_routes == 0
    assert p.closing.path.goal_xyz[0] > 1.3 and p.closing.path.deferred is None
    assert p.episode_info()["target_closing"]["standoff_detours"] == 1
    # Where the protocol CAN look down, the look comes first: the detour waits for the footing sweep.
    t, original = setup_policy()
    tilted = tilt_episode(t, original)
    freeze_global(monkeypatch, t)
    monkeypatch.setitem(t.mapping.__dict__, "update", lambda *a, **kw: world)
    converter, pose = DiscreteActionConverter(tilted.action_spec), AgentPose(0, 0, 0, 0)
    box = [DetectionWire("chair", .9, (280, 200, 360, 280))]
    phases = []
    for step in range(40):
        _, _, pose = drive(t, tilted, converter, pose, step, box)
        phases.append((t.closing.phase, t.closing.path.detours))
        if t.closing.path.goal_xyz is not None:
            break
    assert t.closing.footing_sweeps == 1 and t.closing.path.detours == 1
    assert [detours for phase, detours in phases if phase == "FOOTING"] and not any(
        detours for phase, detours in phases if phase == "FOOTING"), "no detour while the sweep is under way"
    # The rule off: the ring takes the first standing point with a route, however long, and counts no detour.
    q, ep2 = setup_policy(target_closing={"standoff_detour_factor": 0.0})
    freeze_global(monkeypatch, q)
    monkeypatch.setitem(q.mapping.__dict__, "update", lambda *a, **kw: world)
    q.plan(observation(ep2, 0, depth=2))
    old = q.plan(observation(ep2, 1, depth=2))
    assert old.waypoints and length(old) > 6.0 and q.closing.path.detours == 0 and q.closing.standoff_detours == 0
    assert not crosses_unobserved(world, [(0.0, 0.0)] + list(old.waypoints))
    with pytest.raises(ValueError):
        TargetClosingSettings(standoff_detour_factor=-1.0)


def test_a_memory_stop_needs_a_fresh_box_within_the_last_actions_not_one_from_before_an_occluded_approach(monkeypatch):
    """00891/000006: the toilet last boxed at action 80, a 7 m approach round the outside of the bathroom out of its
    sight, an inspection of the wall from 0.9 m, and the approach-history STOP at action 120 on a memory 39 actions
    old. The memory STOP is earned by a path that TRACKED the target: the last fresh box within
    ``history_stop_max_unseen`` actions; older, the inspection goes on and may release."""
    p, ep, goal = arrived_at_a_kept_standoff(monkeypatch, approach_history_m=0.5, approach_history_closed_m=0.5)
    assert p.closing.last_seen == 1
    command = None
    for step in range(20, 27):                      # 19-25 actions since the last fresh box
        command = p.plan(replace(observation(ep, step, depth=1.6), pose=AgentPose(1.15, 0, 0, 0)))
        assert p.closing._history_qualifies()
        assert not command.stop, "no STOP on a memory the approach never refreshed"
    assert p.closing.history_stops == 0 and p.closing.history_stops_unseen >= 1
    assert p.episode_info()["target_closing"]["history_stops_unseen"] == p.closing.history_stops_unseen
    # The bound off: the STOP of before.
    q, ep2, _ = arrived_at_a_kept_standoff(monkeypatch, approach_history_m=0.5, approach_history_closed_m=0.5,
                                           history_stop_max_unseen=0)
    for step in range(20, 27):
        command = q.plan(replace(observation(ep2, step, depth=1.6), pose=AgentPose(1.15, 0, 0, 0)))
        if command.stop:
            break
    assert command.stop and q.closing.history_stops == 1 and q.closing.history_stops_unseen == 0
    with pytest.raises(ValueError):
        TargetClosingSettings(history_stop_max_unseen=-1)


def test_a_fruitless_sweep_cycle_releases_the_verification_before_its_budget():
    """Wiconisco/000014, actions 231-241: the toilet seen once at 3.2 m, one step toward it, and eleven in-place
    turns at the bearing and one turn to each side -- the step had put the toilet behind a jamb, and the same three
    headings cannot bring back what none of them shows. After ``verify_sweep_max_actions`` (6) sweep actions without
    a frame of the candidate the verification is released as at its budget; the rest of the budget is the search's."""
    p, ep = setup_policy()
    p.plan(observation(ep, 0, depth=3.5))
    assert p.closing.active and p.closing.count == 1
    p.detector.detect = lambda rgb: []
    step = 1
    while p.closing.active and step < 12:
        command = p.plan(observation(ep, step, depth=3.5))
        if p.closing.active:
            assert command.info["target_visible"] is False and command.info["sweep_action"] == step
        step += 1
    assert not p.closing.active and p.closing.last_release == "unverified" and p.closing.sweep_releases == 1
    assert step == 8, "six sweep actions, the release on the seventh frame: five actions short of the twelve"
    assert p.episode_info()["target_closing"]["sweep_releases"] == 1
    # Off: the budget alone ends the sweep, as before.
    q, _ = setup_policy(target_closing={"verify_sweep_max_actions": 0})
    q.plan(observation(ep, 0, depth=3.5))
    q.detector.detect = lambda rgb: []
    for step in range(1, 12):
        q.plan(observation(ep, step, depth=3.5))
        assert q.closing.active
    q.plan(observation(ep, 12, depth=3.5))
    assert not q.closing.active and q.closing.sweep_releases == 0
    with pytest.raises(ValueError):
        TargetClosingSettings(verify_sweep_max_actions=-1)
# ── the standoff of a big object (Collierville/000009, 2026-10-15) ───────────────────────────────────
def locked_at_three_metres(monkeypatch, **closing):
    """A chair locked three metres ahead on an empty map; the standoff the lock frames chose is dropped, so the
    next action selects the ring anew on the test's own map."""
    p, ep = setup_policy(target_closing=closing) if closing else setup_policy()
    freeze_global(monkeypatch, p)
    world = OccupancyGrid2D(np.zeros((200, 200), np.int8), OccupancyGrid2DParams(.1, -10, -10))
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    p.plan(observation(ep, 0, depth=3))
    p.plan(observation(ep, 1, depth=3))
    assert p.closing.locked and abs(p.closing.xyz[0] - 3.0) < 0.1 and abs(p.closing.xyz[1]) < 0.1
    p.closing.path.drop()
    p.closing.path.dropped = 0
    return p, ep, world


def cabinet_world(monkeypatch, p, radius_m):
    """The empty map with everything within ``radius_m`` of the locked memory OCCUPIED: a cabinet under a television.

    The memory is a point on the object's near surface and a big object has no floor there. The map says so with
    occupied cells -- the standing floor begins the body's clearance beyond them -- where these fixtures used to
    hand the policy a navmesh projector that refused the points.
    """
    memory = p.closing.xyz
    data = np.zeros((200, 200), np.int8)
    params = OccupancyGrid2DParams(.1, -10, -10)
    world = OccupancyGrid2D(data, params)
    ys, xs = np.mgrid[0:200, 0:200]
    centres_x, centres_y = params.origin_x + (xs + .5) * .1, params.origin_y + (ys + .5) * .1
    data[np.hypot(centres_x - memory[0], centres_y - memory[1]) <= radius_m] = world.values.occupied
    world = OccupancyGrid2D(data, params)
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    return world


def nearest_standing_m(p, ep, world, step, clearance_m):
    """How near the locked memory the agent's standing floor comes at ``clearance_m``, and the cell that is nearest."""
    floor = p.closing.standing_floor(observation(ep, step, depth=3), world, clearance_m)
    xs, ys = floor.cells_xy()
    ranges = np.hypot(xs - p.closing.xyz[0], ys - p.closing.xyz[1])
    index = int(np.argmin(ranges))
    return float(ranges[index]), (float(xs[index]), float(ys[index]))


def test_the_standoff_ring_widens_to_the_terminal_radius_when_no_standoff_point_has_a_route(monkeypatch):
    """A 1.5 m television on its cabinet: every 0.70 m ring point inside the cabinet, against it or behind it, in
    both planners, from 3 m away -- three correct locks released as 'no safe path from here' with the television
    in view. Wider rings in the front arc, out to the terminal radius, find the floor the standoff ring has not."""
    p, ep, _ = locked_at_three_metres(monkeypatch)
    memory = tuple(p.closing.xyz)
    world = cabinet_world(monkeypatch, p, 0.7)
    limit = p.settings.target_closing.terminal_distance_m - p.converter_params.goal_tolerance_m
    for _, clearance_m in p.closing.standing_planners():
        assert nearest_standing_m(p, ep, world, 2, clearance_m)[0] > limit, "no floor the standoff ring could end on"
    command = p.plan(observation(ep, 2, depth=3))
    assert command.waypoints and not command.stop and p.closing.phase == "CLOSE" and p.closing.no_path_steps == 0
    path = p.closing.path
    assert path.widened and path.widenings == 1 and p.closing.widened_standoffs == 1
    assert 0.9 <= math.dist(path.goal_xyz[:2], memory[:2]) <= 1.0 + world.resolution
    assert math.dist(command.waypoints[-1], memory[:2]) <= 1.0 + world.resolution
    assert command.waypoints[-1] == pytest.approx(path.goal_xyz[:2]), "the route ends on the standing cell chosen"
    assert p.closing.standing_floor(observation(ep, 2, depth=3), world).contains(path.goal_xyz[:2])
    assert p.closing.diagnostics()["standoff_widened"] is True and p.closing.diagnostics()["widened_standoffs"] == 1
    # A standoff ring point with floor is still preferred: the widening is only for when it has none.
    q, ep, _ = locked_at_three_metres(monkeypatch)
    q.plan(observation(ep, 2, depth=3))
    assert not q.closing.path.widened and q.closing.widened_standoffs == 0
    assert math.dist(q.closing.path.goal_xyz[:2], q.closing.xyz[:2]) <= 0.75


@pytest.mark.parametrize("configured_m", [None, 0.20])
def test_a_standing_point_keeps_0_25_m_from_observed_obstacles_and_is_asked_again_closer_when_that_has_no_route(
        monkeypatch, configured_m):
    """The floor in front of a cabinet is often drawn narrower than the default planner's standoff (0.25 m). The
    standing points are then asked once more of a planner of the closing's own, relaxed to the retry clearance, and
    the standoff is counted. The retry clearance is the body radius (0.18 m) unless the settings name another: of
    the two measured on 180 MP3D episodes (2026-11-16) the body radius reached more targets than 0.20 m did."""
    overrides = {} if configured_m is None else {"standing_retry_clearance_m": configured_m}
    p, ep, _ = locked_at_three_metres(monkeypatch, **overrides)
    memory = tuple(p.closing.xyz)
    world = cabinet_world(monkeypatch, p, 0.55)
    limit = p.settings.target_closing.terminal_distance_m - p.converter_params.goal_tolerance_m
    (default, roomy_m), (retry, retry_m) = p.closing.standing_planners()
    assert default is None and retry is p.standing_retry_planner and retry is not p.squeeze_planner
    assert roomy_m == p.settings.min_clearance_m == 0.25
    assert p.settings.target_closing.standing_retry_clearance_m == configured_m
    assert retry_m == retry.params.inflate_floor_m == p.standing_retry_clearance_m()
    assert retry_m == (p.settings.body_radius_m if configured_m is None else configured_m)
    assert nearest_standing_m(p, ep, world, 2, roomy_m)[0] > limit >= nearest_standing_m(p, ep, world, 2, retry_m)[0]
    command = p.plan(observation(ep, 2, depth=3))
    path = p.closing.path
    assert command.waypoints and command.info.get("squeeze") is True and path.goal_planner is retry
    assert path.retried == 1 and p.closing.retry_standoffs == 1 and not path.widened
    assert math.dist(path.goal_xyz[:2], memory[:2]) <= limit
    gx, gy = world.world_to_grid(*path.goal_xyz[:2])
    assert (world.grid[gy - 1:gy + 2, gx - 1:gx + 2] == world.values.free).all(), "the body's own cells, all observed free"
    ys, xs = np.nonzero(world.grid == world.values.occupied)
    assert np.hypot(xs - gx, ys - gy).min() * world.resolution >= retry_m, "and the retry clearance from the cabinet"
    assert p.closing.diagnostics()["retry_standoffs"] == 1


def test_floor_that_clears_the_body_radius_alone_is_a_standing_point_unless_the_settings_ask_for_more(monkeypatch):
    """A cabinet 5 cm wider: only cells at the body radius (0.18 m) from it lie on the standoff ring. The default
    retry takes one; a policy configured to keep 0.20 m takes none, and its ring widens for the default planner."""
    p, ep, _ = locked_at_three_metres(monkeypatch)
    world = cabinet_world(monkeypatch, p, 0.60)
    limit = p.settings.target_closing.terminal_distance_m - p.converter_params.goal_tolerance_m
    assert nearest_standing_m(p, ep, world, 2, 0.20)[0] > limit >= nearest_standing_m(p, ep, world, 2, 0.18)[0]
    command = p.plan(observation(ep, 2, depth=3))
    path = p.closing.path
    assert command.waypoints and path.goal_planner is p.standing_retry_planner and not path.widened
    assert path.retried == 1 and p.closing.retry_standoffs == 1 and p.closing.widened_standoffs == 0
    q, ep, _ = locked_at_three_metres(monkeypatch, standing_retry_clearance_m=0.20)
    world = cabinet_world(monkeypatch, q, 0.60)
    command = q.plan(observation(ep, 2, depth=3))
    path = q.closing.path
    assert command.waypoints and path.goal_planner is None and path.widened
    assert path.retried == 0 and q.closing.retry_standoffs == 0 and q.closing.widened_standoffs == 1


def test_the_retry_clearance_lies_between_the_body_radius_and_the_default_standoff():
    for bad in (0.0, True, "0.2", float("nan")):
        with pytest.raises(ValueError, match="standing_retry_clearance_m"):
            TargetClosingSettings(standing_retry_clearance_m=bad)
    for bad in (0.10, 0.30):                                            # under the body radius; over the default standoff
        with pytest.raises(ValueError, match="standing_retry_clearance_m"):
            setup_policy(target_closing={"standing_retry_clearance_m": bad})
    p, _ = setup_policy(target_closing={"standing_retry_clearance_m": 0.25})
    assert p.closing.standing_planners() == [(None, 0.25)], "at the default standoff there is no second planner"
    default, _ = setup_policy()
    assert TargetClosingSettings().standing_retry_clearance_m is None, "the body radius, whatever body the policy is given"
    assert default.standing_retry_clearance_m() == default.settings.body_radius_m == 0.18
    assert "0.25 m from every observed obstacle, and 0.18 m when no route is found" in default.configuration()["standing_points"]
    wide, _ = setup_policy(target_closing={"standing_retry_clearance_m": 0.20})
    assert "and 0.20 m when no route is found" in wide.configuration()["standing_points"]


def test_the_default_planner_is_asked_of_floor_hemmed_in_by_cells_nobody_has_observed(monkeypatch):
    """One floor, two planners. A strip of floor four cells wide, seen through unseen floor, has no cell whose
    whole 0.25 m disc is observed free -- and the first paired runs (2026-11-15) took such standoffs with the
    second planner, in 32 of 85 episodes, where the navigation-mesh runs had taken none in the same 85: a planner
    relaxed further trades a roomy way for a tight one half again as short. The body's own disc observed free is
    the rule; the default planner's standoff is from obstacles the map has SEEN, and unseen cells cast none."""
    p, ep, _ = locked_at_three_metres(monkeypatch)
    memory = tuple(p.closing.xyz)
    params = OccupancyGrid2DParams(.1, -10, -10)
    blank = OccupancyGrid2D(np.zeros((200, 200), np.int8), params)
    data = np.full((200, 200), blank.values.unknown, np.int8)
    data[98:102, 90:126] = blank.values.free          # y in [-0.2, 0.2), x in [-1.0, 2.6): the agent to the ring
    world = OccupancyGrid2D(data, params)
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: world)
    obs = observation(ep, 2, depth=3)
    (default, roomy_m), (retry, retry_m) = p.closing.standing_planners()
    assert default is None and retry is p.standing_retry_planner and roomy_m == 0.25 and retry_m == 0.18
    assert not strict_standing_floor(world, (0.0, 0.0), roomy_m).reachable.any(), "no 0.25 m disc observed free anywhere"
    limit = p.settings.target_closing.terminal_distance_m - p.converter_params.goal_tolerance_m
    for standoff_m in (roomy_m, retry_m):
        assert nearest_standing_m(p, ep, world, 2, standoff_m)[0] <= limit, "and yet floor each planner can stop on"
    assert (p.closing.standing_floor(obs, world, roomy_m).reachable == p.closing.standing_floor(obs, world).reachable).all()
    command = p.plan(obs)
    path = p.closing.path
    assert command.waypoints and command.info.get("squeeze") is None and path.goal_planner is None
    assert path.retried == 0 and p.closing.retry_standoffs == 0 and p.closing.phase == "CLOSE"
    assert math.dist(path.goal_xyz[:2], memory[:2]) <= limit
    gx, gy = world.world_to_grid(*path.goal_xyz[:2])
    assert (world.grid[gy - 1:gy + 2, gx - 1:gx + 2] == world.values.free).all(), "the body's own cells, all observed free"
    assert all(world.grid[world.world_to_grid(*xy)[::-1]] == world.values.free for xy in command.waypoints), "nothing unseen on the way"


def test_a_goal_a_refinement_makes_stale_is_kept_when_no_ring_point_has_a_route(monkeypatch):
    """Collierville/000009, action 15: the standoff stood 1.01 m from the refined memory with a seventeen-waypoint
    route to it; it was dropped as stale for a ring that had no route at all, and the lock was released six
    pathless actions later. Kept over no goal, while it lies within the terminal radius plus the tolerance --
    and while the map still shows it as floor the agent can stand on."""
    p, ep, _ = locked_at_three_metres(monkeypatch, nearest_approaches=0)
    memory = tuple(p.closing.xyz)
    world = cabinet_world(monkeypatch, p, 1.0)               # the cabinet reaches the terminal radius
    s = p.settings.target_closing
    reach = s.terminal_distance_m + world.resolution
    for _, clearance_m in p.closing.standing_planners():
        assert nearest_standing_m(p, ep, world, 2, clearance_m)[0] > reach, "no ring point has floor, at any radius"
    range_m, stale = nearest_standing_m(p, ep, world, 2, p.planner_params.inflate_floor_m)
    assert s.terminal_distance_m < range_m <= s.terminal_distance_m + p.converter_params.goal_tolerance_m
    path = p.closing.path
    path.goal_xyz, path.reference_xyz = (stale[0], stale[1], 0.0), memory
    command = p.plan(observation(ep, 2, depth=3))
    assert command.waypoints and p.closing.phase == "CLOSE" and p.closing.no_path_steps == 0
    assert path.goal_xyz[:2] == pytest.approx(stale) and path.widened
    assert path.stale_kept == 1 and p.closing.stale_standoffs_kept == 1 and path.refinements == 1
    assert p.closing.diagnostics()["stale_standoffs_kept"] == 1
    # Beyond the terminal radius plus the arrival tolerance the stale goal is not kept: no path, as before.
    path.goal_xyz, path.reference_xyz, path.widened = (memory[0] - 1.45, memory[1], 0.0), memory, False
    command = p.plan(observation(ep, 3, depth=3))
    assert p.closing.no_path_steps == 1 and p.closing.phase == "REACQUIRE" and not command.waypoints
    assert command.info["kind"] == "target_closing" and command.info["target_visible"] is True
    assert path.goal_xyz is None and path.stale_kept == 1 and not path.widened
    # ... and neither is one the map no longer shows as standing floor, however near: an obstacle seen on it since.
    path.goal_xyz, path.reference_xyz, path.widened = (stale[0], stale[1], 0.0), memory, False
    gx, gy = world.world_to_grid(*stale)
    blocked = world.grid.copy()
    blocked[gy, gx] = world.values.occupied
    blocked = OccupancyGrid2D(blocked, world.params)
    monkeypatch.setitem(p.mapping.__dict__, "update", lambda *a, **kw: blocked)
    command = p.plan(observation(ep, 4, depth=3))
    assert not command.waypoints and path.goal_xyz is None and path.stale_kept == 1


def arrived_widened_standoff(monkeypatch, widened=True, **closing):
    """The agent at an ARRIVED standoff about 0.95 m from the memory -- found on the widened ring unless told
    otherwise, no closer ring point with floor -- standing 1.1 m from the chair, which fills the frame fresh,
    centred, at 1.2 m (a centred box keeps the refinement on the line of sight, so the standoff stays inside the
    terminal radius and is not made stale by it)."""
    p, ep, _ = locked_at_three_metres(monkeypatch, **closing)
    path = p.closing.path
    path.goal_xyz, path.reference_xyz, path.widened = (2.2, 0.0, 0.0), tuple(p.closing.xyz), widened
    path.frontal_retry = True        # the hand-set goal stands for one already chosen with the lock's normal known
    p.detector.detect = lambda rgb: [DetectionWire("chair", .9, (124, 25, 516, 404))]
    return p, ep, replace(observation(ep, 2, depth=1.2), pose=AgentPose(2.05, 0, 0, 0))
def test_from_a_widened_standoff_the_inspection_steps_and_stops_when_the_step_is_blocked(monkeypatch):
    """The cabinet: the inspection's step toward a fresh range 1.2 m against a 1.05 m limit does not move the agent.
    As close as the floor allows, the target fresh in view: STOP, not 'the inspection saw nothing'."""
    p, ep, frame = arrived_widened_standoff(monkeypatch)
    command = p.plan(frame)
    assert p.closing.path.arrived and p.closing.phase == "INSPECT" and p.closing.inspection_resumptions == 0
    assert not command.stop and command.waypoints and "one step" in command.info["inspect_step"]
    assert p.closing.inspection_stepped == 1 and p.closing.inspection_step_pending
    p.notify_action(frame, DiscreteAction.MOVE_FORWARD)
    blocked = replace(observation(ep, 3, depth=1.2), pose=frame.pose)
    p.notify_blocked(blocked)
    assert p.closing.inspection_blocked and not p.closing.inspection_step_pending
    command = p.plan(blocked)
    assert command.stop and p.closing.closest_approach_stops == 1 and p.closing.inspection_releases == 0
    assert "closest reachable approach" in command.info["reason"] and "blocked" in command.info["reason"]
    assert command.info["measured_m"] == pytest.approx(1.2, abs=0.05) and command.info["target_visible"] is True
    assert p.closing.diagnostics()["closest_approach_stops"] == 1 and p.closing.rejected == []
def test_from_a_widened_standoff_the_inspection_stops_once_its_steps_are_spent(monkeypatch):
    p, ep, frame = arrived_widened_standoff(monkeypatch)
    assert not p.plan(frame).stop and p.closing.inspection_stepped == 1
    p.notify_action(frame, DiscreteAction.MOVE_FORWARD)                      # the step moved the agent: not blocked
    p.closing.inspection_stepped = TargetClosingSettings().inspection_max_steps
    command = p.plan(replace(observation(ep, 3, depth=1.2), pose=frame.pose))
    assert not p.closing.inspection_blocked
    assert command.stop and p.closing.closest_approach_stops == 1 and "steps are spent" in command.info["reason"]
def test_the_closest_approach_stop_needs_a_widened_standoff_and_can_be_switched_off(monkeypatch):
    """From a standoff on the ring itself a fresh range a step beyond the limit is stepped toward by the inspection
    (since 2026-11-09: the arrived route's idle result was a TURN, and zsNo4HB9uLZ/000078 spun off its cushion),
    and a blocked step there is NOT the closest-approach STOP -- that needs a widened standoff; and the switch
    restores the no-STOP rule for a widened standoff too."""
    p, ep, frame = arrived_widened_standoff(monkeypatch, widened=False)
    command = p.plan(frame)
    assert not command.stop and p.closing.phase == "INSPECT" and p.closing.closest_approach_stops == 0
    assert command.waypoints and "one step" in command.info["inspect_step"], "the inspection's step, not an idle turn"
    assert p.closing.arrived_step_out_inspections == 1 and p.closing.inspection_resumptions == 0
    p.notify_action(frame, DiscreteAction.MOVE_FORWARD)
    blocked = replace(observation(ep, 3, depth=1.2), pose=frame.pose)
    p.notify_blocked(blocked)
    command = p.plan(blocked)
    assert not command.stop and p.closing.closest_approach_stops == 0, "on the ring itself a blocked step is no STOP"
    q, ep, frame = arrived_widened_standoff(monkeypatch, closest_approach_stop=False)
    command = q.plan(frame)
    assert not command.stop and command.waypoints and q.closing.closest_approach_stops == 0
    q.notify_action(frame, DiscreteAction.MOVE_FORWARD)
    blocked = replace(observation(ep, 3, depth=1.2), pose=frame.pose)
    q.notify_blocked(blocked)
    assert not q.plan(blocked).stop and q.closing.closest_approach_stops == 0
    with pytest.raises(ValueError):
        TargetClosingSettings(closest_approach_stop=1)
def test_a_pending_inspection_step_does_not_outlive_its_frame(monkeypatch):
    """The blocked hook speaks before the next frame; a block reported later belongs to another command."""
    p, ep, frame = arrived_widened_standoff(monkeypatch)
    p.plan(frame)
    assert p.closing.inspection_step_pending
    p.notify_action(frame, DiscreteAction.TURN_LEFT)                         # the converter turned: no step was tried
    assert not p.closing.inspection_step_pending
    again = replace(observation(ep, 3, depth=1.2), pose=frame.pose)
    p.plan(again)
    assert p.closing.inspection_step_pending and p.closing.inspection_stepped == 2, "the next frame asks for the step again"
    p.notify_action(again, DiscreteAction.MOVE_FORWARD)
    later = replace(observation(ep, 4, depth=1.2), pose=frame.pose)
    p.closing.observe(later)
    assert not p.closing.inspection_step_pending
    p.closing.note_blocked()
    assert not p.closing.inspection_blocked, "a block after the frame changed is not the inspection step's"


def test_the_closing_bound_releases_the_lock_instead_of_ending_the_episode(monkeypatch):
    """The GT-oracle sweep of 2026-10-26 ended 34 episodes with 'closing action bound reached' at a mean step 242,
    six of them inside a metre of the goal. The bound ends the LOCK: released without a rejection, the spot boxed
    in, one turn, and the search resumes; ``release_on_bound=False`` restores the error."""
    p, ep, near = locked_at_two_metres(monkeypatch, max_closing_steps=4, nearest_approaches=0)   # nothing to walk to:
    monkeypatch.setattr(p.closing.path, "command", lambda *a, **kw: None)                        # the wait runs into the bound
    monkeypatch.setattr(p.camera_control, "begin_inspection", lambda *a, **kw: False)
    pose = AgentPose(0.4, 0, 0, 0)
    command = None
    for step in range(2, 12):
        command = p.plan(replace(observation(ep, step, depth=1.6), pose=pose))
        if not p.closing.active:
            break
    assert not p.closing.active and p.closing.phase == "RELEASED" and p.closing.bound_releases == 1
    assert command.info["kind"] == "target_released" and "closing action bound reached" in command.info["reason"]
    assert p.closing.rejected == [], "the candidate was not disproved"
    assert len(p.closing.boxed_in) == 1 and p.closing.diagnostics()["bound_releases"] == 1
    assert step <= 6, "released at the bound, not after it"
    p, ep, near = locked_at_two_metres(monkeypatch, max_closing_steps=4, release_on_bound=False, nearest_approaches=0)
    monkeypatch.setattr(p.closing.path, "command", lambda *a, **kw: None)
    monkeypatch.setattr(p.camera_control, "begin_inspection", lambda *a, **kw: False)
    with pytest.raises(RuntimeError, match="closing action bound reached"):
        for step in range(2, 12):
            p.plan(replace(observation(ep, step, depth=1.6), pose=pose))
