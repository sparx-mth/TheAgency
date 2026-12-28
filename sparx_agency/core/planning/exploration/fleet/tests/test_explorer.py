"""Two FleetExplorers in a toy building, with and without sharing, end to end."""
import dataclasses
import math

import numpy as np
import pytest

from sparx_agency.core.planning.exploration.falcon.params import FalconParams
from sparx_agency.core.planning.exploration.fleet import Capabilities, ClaimSettings
from sparx_agency.core.planning.exploration.fleet.explorer import ExplorerSettings, FleetExplorer
from sparx_agency.core.planning.exploration.fleet.falcon_step import FleetFalconStep
from sparx_agency.core.planning.exploration.fleet.own_map import BodyPose, FleetMapSettings, OwnMap
from sparx_agency.core.planning.exploration.fleet.radio import Radio, RadioSettings
from sparx_agency.core.planning.exploration.fleet.tests import sim2d
from sparx_agency.core.planning.planners.astar.params import WeightedAStarParams
from sparx_agency.core.planning.trackers.multi_axis_follower.params import MultiAxisFollowerParams

DT = 0.1
CLAIM_RADIUS = 1.0
STARTS = {"d1": BodyPose(2.0, 2.5, 1.0, 0.0), "d2": BodyPose(2.0, 5.5, 1.0, 0.0)}
MAP = FleetMapSettings(origin_xy=(-10.0, -12.0), size_m=34.0, resolution_m=0.1, stride=1, band_top_m=1.6,
                       body_radius_m=0.25)


def explorer(drone_id, sharing):
    capabilities = Capabilities(drone_id, "toy", sim2d.FOV, sim2d.MAX_DEPTH, 1.2, 0.5, 0.26)
    step = FleetFalconStep(FalconParams(planning_deadline_s=5, cell_size_m=2.0, scope_radius_m=3.0),
                           WeightedAStarParams(inflate_radius_m=0.25, inflate_floor_m=0.25), body_radius_m=0.25)
    return FleetExplorer(capabilities, OwnMap(drone_id, MAP), step,
                         ExplorerSettings(sharing=sharing, target_timeout_s=30.0),
                         MultiAxisFollowerParams(cruise_speed=0.5, lateral_speed_max=0.4),
                         ClaimSettings(claim_radius_m=CLAIM_RADIUS))


def fly(sharing, seconds=90.0):
    walls = sim2d.two_room_building()
    drones = {name: sim2d.KinematicDrone(pose) for name, pose in STARTS.items()}
    brains = {name: explorer(name, sharing) for name in STARTS}
    radio = Radio(list(STARTS), RadioSettings(latency_s=0.0))
    log = {"messages": 0, "claim_overlaps": 0, "collisions": 0, "travel": {n: 0.0 for n in STARTS}}
    for tick in range(int(seconds / DT)):
        now = tick * DT
        for receiver, payload in radio.deliver(now):
            brains[receiver].receive(payload)
        for name, brain in brains.items():
            drone = drones[name]
            if tick % 2 == 0:
                brain.on_depth(sim2d.render_depth(walls, drone.pose), drone.pose, sim2d.INTRINSICS,
                               0.1, sim2d.MAX_DEPTH)
            command, outgoing = brain.tick(drone.pose, now, DT)
            for payload in outgoing:
                radio.send(name, payload, "fleet", now)
                log["messages"] += 1
            before = (drone.pose.x, drone.pose.y)
            drone.apply(command.vx, command.vy, command.vz, command.wz, DT)
            log["travel"][name] += math.dist(before, (drone.pose.x, drone.pose.y))
            log["collisions"] += drone.inside_wall(walls)
        if tick == int(20.0 / DT):
            log["merged_over_own_at_20s"] = {n: known(b.state.grid.merged()) / known(b.own_map.world)
                                             for n, b in brains.items()}
        targets = [b.target.xy for b in brains.values() if b.target is not None]
        if sharing and len(targets) == 2 and math.dist(*targets) < CLAIM_RADIUS:
            log["claim_overlaps"] += 1
    return brains, log


def test_a_drone_that_cannot_move_gives_up_its_target_and_marks_the_block():
    """An obstacle the camera misses: the drone turns, but every translation is absorbed."""
    walls = sim2d.two_room_building()
    drone = sim2d.KinematicDrone(BodyPose(STARTS["d1"].x, STARTS["d1"].y, 1.2, 0.0))
    brain = explorer("d1", sharing=True)
    sent = []
    for tick in range(int(60.0 / DT)):
        if tick % 2 == 0:
            brain.on_depth(sim2d.render_depth(walls, drone.pose), drone.pose, sim2d.INTRINSICS, 0.1,
                           sim2d.MAX_DEPTH)
        command, outgoing = brain.tick(drone.pose, tick * DT, DT)
        drone.apply(0.0, 0.0, 0.0, command.wz, DT)
        sent += outgoing
    assert brain.stuck_events >= 1
    assert any('"FailedViewpoint"' in payload for payload in sent)
    record = brain.stuck_log[0]
    assert len(brain.stuck_log) == brain.stuck_events
    assert -math.pi <= record["push_off_camera_rad"] <= math.pi
    assert len(record["map_ahead_0.2_0.4_0.6m"]) == 3
    assert record["window_path_m"] == 0.0 and record["window_net_m"] == 0.0   # pinned: no motion at all


def test_after_a_block_the_drone_backs_away_from_it_before_replanning():
    brain = explorer("d1", sharing=True)
    brain._turned_rad = brain.settings.look_around_rad
    brain._camera = object()
    brain._push_heading = 0.0                      # it was pushing along world +x
    brain._backoff_until = 5.0
    command, _ = brain.tick(BodyPose(2.0, 2.5, 1.2, math.pi / 2), now_s=4.0, dt=DT)
    world_vx = -command.vy                          # body facing +y: body -y is world +x
    assert world_vx < -0.1 and abs(command.wz) == 0.0


def turn_in_place(brain, heading_of, seconds=9.0, wz=0.6):
    stuck = False
    for tick in range(int(seconds / DT)):
        brain._now = tick * DT
        brain._track_motion(BodyPose(3.9, 21.8, 1.2, heading_of(brain._now)), 0.0, 0.08, wz)
        stuck = stuck or brain._stuck(brain._now)
    return stuck


def test_a_drone_pinned_so_it_cannot_turn_is_stuck():
    """Run 20261221_105931: R2 pressed into a wall asked for 0.6 rad/s for 60 s and never turned."""
    brain = explorer("d1", sharing=True)
    assert turn_in_place(brain, heading_of=lambda t: 0.0)
    assert brain._stuck_kind == "turn"


def test_a_drone_that_turns_as_asked_is_not_stuck():
    assert not turn_in_place(explorer("d1", sharing=True), heading_of=lambda t: 0.6 * t)


def known(world):
    return int(np.count_nonzero(world.grid != world.values.unknown))


@pytest.fixture(scope="module")
def shared_run():
    return fly(sharing=True)


@pytest.fixture(scope="module")
def solo_run():
    return fly(sharing=False)


def test_both_drones_explore_without_hitting_a_wall(shared_run):
    _, log = shared_run
    assert log["collisions"] == 0
    assert all(distance > 2.0 for distance in log["travel"].values()), log["travel"]


def test_mid_mission_each_drone_knows_more_than_it_saw_itself(shared_run):
    """Measured at 20 s: by the end both may have flown everywhere and seen it all themselves.
    Starting 3 m apart in one room they overlap a lot, so this checks flow, not its size."""
    _, log = shared_run
    for drone, ratio in log["merged_over_own_at_20s"].items():
        assert ratio > 1.0, (drone, ratio)


def test_drones_do_not_chase_the_same_spot(shared_run):
    _, log = shared_run
    assert log["claim_overlaps"] <= 2, log


def test_without_sharing_nothing_is_sent_and_each_map_is_its_own(solo_run):
    brains, log = solo_run
    assert log["messages"] == 0
    for brain in brains.values():
        assert known(brain.state.grid.merged()) == known(brain.own_map.world)


def union_known(brains):
    union = MAP.empty_shared_grid()
    for name, brain in brains.items():
        union.replace_layer(name, brain.own_map.world.grid)
    return known(union.merged())


def test_both_arms_map_most_of_the_building_through_the_door(shared_run, solo_run):
    building_cells = sim2d.two_room_building().size
    for brains, _ in (shared_run, solo_run):
        assert union_known(brains) >= 0.85 * building_cells


def test_sharing_maps_the_same_building_for_less_flying(shared_run, solo_run):
    """The feasibility claim: shared maps and claims cut duplicated flight. One deterministic
    trajectory gave ratios of 0.55-0.92 across equivalent code variants, so only "less" is asserted;
    the campaigns in entry 052 carry the size of the effect."""
    shared_travel = sum(shared_run[1]["travel"].values())
    solo_travel = sum(solo_run[1]["travel"].values())
    assert union_known(shared_run[0]) >= 0.95 * union_known(solo_run[0])
    assert shared_travel < solo_travel, (shared_travel, solo_travel)


def test_a_fresh_detour_around_a_wall_is_followed_from_its_start():
    """Run 20261215_134047: re-anchoring by straight-line distance kept only the leg behind the wall."""
    from sparx_agency.core.planning.exploration.fleet.falcon_step import StepResult, Target
    brain = explorer("d1", sharing=False)
    detour = ((2.0, 4.0), (2.0, 5.0), (0.5, 5.0), (0.5, 3.0), (0.5, 1.0))   # north, west, back south
    brain.step.plan = lambda *args, **kwargs: StepResult("planned", Target((0.5, 1.0), 0.0, detour))
    brain._plan(BodyPose(1.2, 2.5, 1.2, 0.0), now_s=0.0)   # 0.7 m from the last leg, through the wall
    assert brain.follower.active_path == list(detour)


def test_repeated_pushes_into_one_spot_block_the_way_ahead():
    walls = sim2d.two_room_building()
    brain = explorer("d1", sharing=False)
    body = BodyPose(STARTS["d1"].x, STARTS["d1"].y, 1.2, 0.0)
    brain.on_depth(sim2d.render_depth(walls, body), body, sim2d.INTRINSICS, 0.1, sim2d.MAX_DEPTH)
    brain._push_heading = 0.0
    for push in range(3):
        brain.stuck_log.append({"x": body.x, "y": body.y})
        brain._block_repeated_push(body)
        assert len(brain.step.blocked_regions) == (1 if push == 2 else 0)
    (cx, cy), radius = brain.step.blocked_regions[0]
    assert (cx, cy) == pytest.approx((body.x + radius, body.y))


def search_explorer(drone_id, sharing):
    brain = explorer(drone_id, sharing)
    brain.settings = dataclasses.replace(brain.settings, search_label="toilet")
    return brain


@pytest.mark.parametrize("sharing", [True, False])
def test_a_find_stops_every_drone_in_both_arms(sharing):
    finder, peer = search_explorer("d1", sharing), search_explorer("d2", sharing)
    finder.report_detection("toilet", 5.0, 1.0, 0.4, 1.0, 10.0)
    sent = finder._flush()
    assert any('"Detection"' in payload for payload in sent)
    for payload in sent:
        peer.receive(payload)
    assert peer.found
    command, _ = peer.tick(BodyPose(2.0, 2.0, 1.2, 0.0), 11.0, DT)
    assert peer.mode == "found" and (command.vx, command.vy, command.wz) == (0.0, 0.0, 0.0)


def test_another_label_does_not_stop_the_search():
    brain = search_explorer("d1", sharing=True)
    brain.report_detection("chair", 5.0, 1.0, 0.4, 1.0, 10.0)
    assert not brain.found


def test_without_a_search_label_a_detection_stops_nothing():
    brain = explorer("d1", sharing=True)
    brain.report_detection("toilet", 5.0, 1.0, 0.4, 1.0, 10.0)
    assert not brain.found
