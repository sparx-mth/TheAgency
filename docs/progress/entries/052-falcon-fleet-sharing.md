# 052 - Cooperative FALCON: a small Sphera fleet that shares what it learns

**Branch:** `daphna/falcon-fleet-sharing` (off `daphna/objnav-detector-workflow` at `4cf093c2`)
**Status:** in progress -- running end to end on two SJTU drones in Gazebo (2026-12-14, see the last section);
the Sphera stage 2 plan below is parked, not abandoned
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
- [x] Stage 2 core (`codec`, `radio`, `own_map`, `falcon_step`, `explorer`, `ObservedMap.origin_xy`) with tests.
- [x] Pivot to Gazebo/SJTU (user, 2026-12-14): several namespaced drones per world, ROS2 nodes, launcher, metrics.
- [x] First A/B pairs in the hospital world.
- [ ] Repeated A/B trials (several seeds and spawn pairs) before any claim about sharing.
- [ ] Reduce stuck events: the 2.5D map misses obstacles the drone then pushes into.
- [ ] Bring up R1 + R2 in Sphera with the same explorer (needs a Rooster adapter for pose, depth and cmd_vel).

## Gazebo / SJTU (2026-12-14)

Moved from Sphera to the SJTU drone in Gazebo: native ROS2, ground-truth odometry
and simulator depth (no DA3, no GPU), several drones per world. The native ROS1
FALCON and the bridge are not used; each drone runs the planar port.

What was built:
- `robots/SJTU`: `SJTU_DRONES="d1:x,y,z,yaw;d2:..."` spawns namespaced drones
  (`sim_overlay/.../fleet_spawn.py`, overlay launch file), `adapters/drone_topics.py`.
- `core/planning/exploration/fleet`: `own_map`, `codec`, `radio`, `falcon_step`
  (local FALCON, else nearest reachable unclaimed frontier), `explorer` (altitude
  hold, look-around, multi-axis following, claims, stuck detection and back-off).
- `tasks/planning/falcon_fleet`: per-drone node, radio node, hospital config,
  `run_fleet_sjtu.sh`, metrics and `summary.json`. Venv `~/venvs/falcon_fleet` (README).

Found and fixed on the way:
- **Two drones flew one body.** `plugin_drone.cpp` resolves `<bodyName>` with
  `world->EntityByName`, so both plugins drove the first drone's `base_link`: same
  pose on both, altitude stuck at 2.89 m. The fleet path strips `<bodyName>`.
- **Host saw topics but no data** with Fast DDS shared memory to the root container;
  the launcher sets `fastdds_udp_only.xml`.
- **`WaypointFollower` clipped a pillar**: its yaw bursts assume an XTEND coast; the
  holonomic SJTU uses `MultiAxisFollower`.
- **Relocation chased its own cell and wall slivers**: minimum relocation distance,
  minimum frontier size, reached relocations never offered again.
- **Stuck detection boxed a drone in** by marking blocks while pressed against them;
  it now backs off 0.4 m before replanning.

Results, two drones, hospital, 300 s, one run per arm on the same code (`30e62aaf`):

| | fleet coverage (union) | fleet travel | radio |
|---|---|---|---|
| sharing on | 630 m² | 130 m | 400 kB total (~0.7 kB/s per drone) |
| sharing off | 509 m² | 79 m | 0 |

Toy building (`tests/test_explorer.py`, deterministic): same coverage (~97 %) with
sharing for about half the flight (24 m vs 44 m).

**What this does and does not show.** Feasible: the whole loop runs in Gazebo, maps
merge live (at 30 s a drone's merged map was 2.5x its own), claims keep the drones
apart, and the traffic is tiny. Not yet shown: that sharing beats no sharing in the
hospital. One run per arm, and the no-sharing arm lost a drone to an early
"exhausted" after 9 m, which inflates the gap. Stuck events (1-4 per drone per
5 min) show the 2.5D band misses obstacles. Collisions are not counted: the host
ROS has no `gazebo_msgs` for `bumper_states`.
