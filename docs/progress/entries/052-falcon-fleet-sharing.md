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
- [x] Repeated A/B campaign: 4 spawn pairs x 2 repeats x 2 arms (see below). No measurable gain from sharing yet.
- [ ] A campaign where the drones' areas overlap (shared start region, longer runs), where sharing has something to give.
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

### Campaign (2026-12-14, `campaign_sjtu.sh`, code `ad109790`)

Two drones, hospital, 300 s per run, 4 spawn pairs x 2 repeats x 2 arms = 16 runs,
arm order alternating. Two fixes came out of the first, aborted campaign: depth is
now placed at the pose interpolated at the image's own stamp (CPU-rendered depth
arrives at ~3.4 Hz and late, and pairing it with the latest odometry rejected every
frame in heavier scenes), and the (-8, 8) start is gone (a drone taking off there
drifts under furniture and stays pinned at 0.67 m).

| | coverage (union) mean ± sd | travel mean ± sd | m² per m flown | radio |
|---|---|---|---|---|
| sharing on | 567 ± 194 m² | 108 ± 34 m | 5.3 ± 0.9 | ~370 kB per run |
| sharing off | 531 ± 131 m² | 93 ± 28 m | 6.0 ± 1.7 | 0 |

Paired by spawn pair and repeat (n = 8): coverage on − off = +36 ± 188 m², sharing
ahead in 4 of 8. **No measurable difference**: the run-to-run spread (the same pair
gave 505 and 817 m² on two repeats) is five times the mean gain. Sharing drones flew
slightly more, not less.

Why the hospital does not show what the toy building does: the pairs start far
apart in a large building and, in 300 s, rarely work the same area, so there is
little duplicated effort for claims and merged maps to remove. Stuck events add
noise to every run. The next useful experiment starts both drones in one region
(or runs much longer) so their areas overlap, and reduces stuck events first.

### Overlap campaign, overnight (2026-12-15, code `4e4a4341`)

Both drones start 1.5-4.5 m apart in one region so their work overlaps. 3 spawn pairs
(P1 (1,1)+(2.4,-1.1); P2 (5,10)+(3.9,11); P3 (7.9,-8.7)+(5.2,-12.2)) x 5 repeats x
2 arms, 600 s per run, 30 runs, arm order alternating, run under `systemd-inhibit`.
Four candidate starts were rejected by 60 s checks first ((-4.5,-12) sometimes
`start_not_safe`, (10.7,4.5) pins under furniture).

| | coverage (union) | travel | overlap | time to 400 m² |
|---|---|---|---|---|
| sharing on | 652 ± 302 m² | 150 ± 97 m | 0.40 | 144 ± 77 s (reached in 10/15) |
| sharing off | 615 ± 223 m² | 155 ± 70 m | 0.40 | 170 ± 79 s (reached in 12/15) |

Paired (n = 15): coverage +37 ± 345 m², sharing ahead in 9 of 15. Without P2, which
fails for a reason below: +137 m² mean, sharing ahead in 8 of 10 pairs (P1 and P3).

**P2 exposes a sharing bug, not noise.** With sharing, 4 of 5 P2 runs ended near
265 m² after 15-30 m of flight: the two drones converged within ~0.5 m, then d2 sat in
`start_not_safe` for the rest of the run and d1 in `waiting`/`exhausted`. Each drone's
depth camera maps the other drone as an obstacle; merged with occupied winning ties, a
drone's own cell becomes occupied in its own planning map, so it refuses to plan, and
the stale "drone-shaped wall" stays in the peer's layer after the drone moves. Without
sharing a drone never receives the map in which it appears as a wall.

Fix to make before the next campaign: erase the cells around every known drone pose
(own and peers, from `PoseReport`) from each drone's own layer before it is shared,
and keep peers out of the plan as a moving cost around their current pose instead.

### Campaign 2, after the peer-as-wall fix (2026-12-15 08:06-13:16, code `592d16bc`)

Same design as the overnight overlap campaign: P1-P3, 5 repeats, both arms, 600 s, 30 runs.

| | coverage (union) | travel | overlap | m² per m flown | time to 400 m² |
|---|---|---|---|---|---|
| sharing on | 694 ± 264 m² | 187 ± 73 m | 0.30 | 4.2 | 195 s |
| sharing off | 704 ± 161 m² | 216 ± 36 m | 0.50 | 3.3 | 182 s |

Paired by spawn pair and repeat (n = 15):
- **overlap**: sharing lower in **13 of 15** (−0.2 mean): the drones split the work.
- **area per metre flown**: sharing higher in **12 of 15** (+0.9 m²/m).
- **travel**: sharing flies 30 m less on average (9 of 15).
- **coverage in 10 min**: no difference (−10 ± 356 m², 7 of 15). Time to 400 m²: no difference.
- **P2 no longer deadlocks**: the shared arm mapped 470-1042 m² (mean 693) against ~265 m² before the fix.
  One shared run (P1 r3) still stalled at 194 m² after 18 m.

**Reading.** Sharing does what it is built for: less duplicated work and more area per metre
flown. It does not yet turn that into more area in a fixed 10 minutes, because each drone's own
progress (door-frame contacts, slow relocations) limits how much new ground it covers.

**Office commit `d53774ca` breaks the toy-building test** (`tests/test_explorer.py`): with it the
sharing arm hits a wall twice and covers 65 % of the building against 96 % without sharing; three
tests fail. Campaign 2 predates it. Find which of its five changes causes this before using it.

### Why the toy test broke after `d53774ca` (2026-12-15 evening)

Disabling `d53774ca`'s five changes one at a time on the toy sharing run: yield-to-closer-peer,
the flown-line way out and the repeated-push block changed nothing; dropping either the no-re-anchor
follower or the line-of-sight frontier thinning "fixed" it. Two levers that each fix it pointed at a
latent bug they only expose by moving the trajectory, and the collisions showed it:
- **The trail radius (0.3 m, from `592d16bc`) freed wall faces.** Drones pass walls ~0.26 m away;
  with a cell of map blur the face cells' centres sit 0.25 m off, inside 0.3 m, so the trail erased
  them and opened the pillar's unknown inside as a frontier both drones circled for 70 s. Now 0.2 m
  (half width 0.26 m less half a cell); `test_a_wall_passed_at_standoff_keeps_its_face` fails at 0.3.
- **Local FALCON planned through escape cells.** It reads cost as finite-or-not, so the escape
  bubble around a drone pressed into a standoff looked like open floor; two routes grazed the
  pillar. Local FALCON now gets a strict cost; escape and flown cells serve the cost-weighted
  global path only, and `start_not_safe` falls through to it.

All five office changes stay. The toy flight-ratio assertion now asks only that sharing flies less
than not sharing: one deterministic trajectory gave 0.55-0.92 across equivalent code variants, so the
former `< 0.8` tested a trajectory, not the code. Campaigns hold the effect size.

### Campaign 3 is void (2026-12-15 23:50 to ~03:40)

Meant to rerun the overlap campaign on `4c2758b4`. 26 of 30 runs started before the session was
closed; **none is usable**. Sim time reached per 600 s run halved run after run (609, 308, 156, 70 s),
no run saved its own maps, and the 15-minute load average reached 398.

Cause: `d53774ca` started the nodes as `ros_run <node> &`, where `ros_run` is a shell function. That
backgrounds a subshell: `$!` is the subshell, and a background subshell in a non-interactive shell
ignores SIGINT, so the cleanup's `kill -INT` never reached a node. Every run left its three nodes
flying on; they piled up, fought over the same topics and starved Gazebo. Fixed in `f7b54b72`: nodes
are started directly in the background so `$!` is the node, and anything alive after SIGINT gets
SIGTERM. A 60 s check run saved both maps and left no node behind. Campaign 3 must be rerun.
