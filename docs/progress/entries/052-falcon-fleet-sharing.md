# 052 - Cooperative FALCON: a small Sphera fleet that shares what it learns

**Branch:** `daphna/falcon-fleet-sharing` (off `daphna/objnav-detector-workflow` at `4cf093c2`)
**Status:** in progress -- stage 1 (ROS-free sharing core) done; stage 2 (ROS2 on Sphera) planned, awaiting approval
**Roadmap item:** Feasibility of cooperative FALCON exploration on Sphera

## Goal
Several drones in Sphera, each running its own 2.5D FALCON, explore together by sharing compact facts:
occupancy, frontier/area split, object detections, poses, intents, failed viewpoints, searched regions and
status. **No video or images between drones.** The aim is the most useful shared information, not the most
drones: a fleet of two or three is enough.

## Decisions
- **Planner:** our planar port (`core/planning/exploration/falcon/`), not the native HKUST FALCON. The native
  one (ROS1, `tasks/planning/falcon/`) takes only depth + pose and exposes no frontier or goal input, so shared
  data could not change its decisions without patching its C++.
- **Simulator:** Sphera (Rooster). Adding drones there is easy; some Sphera versions also offer EVO, so every
  shared message is platform-neutral and each drone publishes a `Capabilities` card.
- **Frame:** Sphera ground truth is global, so all drones already share one world frame; no map alignment.
- **Merge rule:** one layer per drone (lost or repeated patches never double-count); occupied wins ties.
- **Claims:** a peer's committed viewpoint blocks a radius at any yaw; claims expire when a drone goes silent;
  on a clash the earlier claim wins, ties to the smaller drone id.

## Stage 1 - done (`a55c5412`)
- `core/planning/exploration/fleet/`: `messages.py`, `grid_merge.py`, `claims.py`, `detections.py`,
  `fleet_state.py`, README.
- `FalconPlanner.set_peer_constraints(claimed, peer_rejected)`: the planner skips peer-claimed and peer-failed
  viewpoints; with no peers its behaviour is unchanged.
- Tests: 25 fleet tests pass in `ros_py310`; all 40 (fleet + `test_falcon.py`, 2 new) pass in `objnav-habitat`.
  `test_falcon.py` cannot run in `ros_py310` (no `skimage`).

## Stage 2 - plan, awaiting approval
Per drone a `falcon_fleet_node`: own map from DA3 depth, merged with peers, FALCON on the merged grid, peer
constraints, `WaypointFollower` -> `/Rx/cmd_vel`. All inter-drone traffic goes through one `fleet_radio_node`
(rate and bandwidth limits, seeded drops, latency, byte counts), so communication is explicit and measurable.

Existing processes, started once per drone with no code change:

| Process | Per drone `Rx` |
|---|---|
| Ground-truth localization | `rooster_id:=Rx` -> `/Rx/localization` |
| Video trigger + frame publisher | `--drone-id Rx --port 5001+i` |
| DA3 depth processor | topics and dir overridden via `--ros-args` |
| Command unit (takeoff, keep-alive) | `rooster_id:=Rx`, unique `__node:=` |
| Twist adapter | `--rooster-id Rx --cmd-vel-topic /Rx/cmd_vel` (global `/cmd_vel` default left as is) |

New files:
- `fleet/codec.py` (JSON over `std_msgs/String`; grid patches zlib + base64; no msg package),
  `fleet/radio.py`, `fleet/own_map.py` (wraps `ObservedMap`, emits patches),
  `fleet/explorer.py` (`FleetExplorer`, ROS-free; a two-drone test on a synthetic map).
- `tasks/planning/falcon_fleet/`: `falcon_fleet_node.py`, `fleet_radio_node.py`, `config/fleet_sphera.yaml`,
  `run_fleet_sphera.sh` (mirrors `mission_control`'s Rooster launch order, minus the FALCON container, bridge
  and RViz), README.

One change to existing code: `ObservedMap` gets an optional `origin_xy` so every drone's map shares one origin
(today it centres on the first pose).

Sphera evaluation: one drone with sharing off; two drones without sharing; two drones with full sharing.
Compare coverage over time, overlap between drones and traffic volume.

## Risks and open points
- Sphera has no depth: one DA3 per drone, so N times the GPU load.
- Rooster camera: 135 deg horizontal confirmed, 90 deg vertical unverified, no tilt value found (assume level).
- Depth comes out at 546x364 while the calibration is for 540x360: scale the intrinsics.
- `WaypointFollower` moves one axis at a time: slow but safe.
- `sphera_common_interfaces` exists only in Sphera's `it` container, so the node reads `/Rx/localization`.
- EVO's Sphera interface is unknown; it joins as a later stage.

## Steps
- [x] Survey: Sphera multi-drone addressing, the native FALCON stack's single-drone assumptions, the planar port's inputs.
- [x] Stage 1: ROS-free sharing core and the planner hook, with tests.
- [ ] Stage 2 approval.
- [ ] Stage 2: core (`codec`, `radio`, `own_map`, `explorer`, `ObservedMap.origin_xy`) with tests.
- [ ] Stage 2: ROS2 nodes, config and launcher.
- [ ] Bring up R1 + R2 in Sphera and run the three-arm comparison.
