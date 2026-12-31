# Handoff — FALCON fleet object search (Sphera)

## 2026-12-31 — trail fix confirmed; the weekend Sphera queue (until Sunday 03.01 07:00)

Branch `daphna/falcon-fleet-sharing` at `3775ebe4` (pushed). The fleet code is the **trail fix alone**. The
"seen nothing" marking, the arrival hysteresis and the frame hold are parked, not committed:
`~/falcon_fleet_runs/patches/stuck_all_20261231.patch` (diff against `747ecc64`).

### Why the trail fix alone

- **Marking without the frame hold** (arm `nohold`): 85/100 found, 252 stuck, least time at the Iskander (7,096 s).
  The marking cuts the pull into the vehicle but adds stuck events elsewhere, cause not checked. The frame hold
  was a small part (263 to 252); the hysteresis none at all.
- **The simulator never withheld message types** (it gave the radio the kind `"fleet"`), so Intent and
  FailedViewpoint flew there and not in Sphera. Fixed in `ada4e7f2`. Rerun on the corrected simulator:

| Arm (corrected simulator, 5 targets x 20 seeds) | Found /100 | Stuck | s at the Iskander | Median find s |
|---|---|---|---|---|
| no fix | 92 | 377 | 9,644 | 236 |
| trail fix | 88 | 185 | 8,318 | 235 |

  Paired: stuck fewer in 62 runs, more in 2; when both find, the fix is faster in 29, slower in 11. Finds lost 5,
  gained 1, all Citizen: watch it in the campaign. The withheld types barely moved any number (1-3%).
- **Sphera check, 31.12** (`~/falcon_fleet_runs/sphera_check_20261231/`, 4 runs, no prior), per run against the
  28.12 baseline: Citizen stuck 8.0 to 7.0, found 1/2; Soldier stuck 9.6 to 6.5, found 2/2 (the baseline's
  Soldier finds are undercounted: old 0.3 m sighting radius). Too few runs to call; same direction as the
  simulator, not the halving.

### New since 30.12

- **`radio_traffic.jsonl`** in every run, Sphera and simulator: each message with payload, bytes and fate
  (sent, throttled, withheld, lost to whom), and each delivery by id. For debugging and offline replay.
- **LikeC4 model** `docs/diagrams/falcon_fleet/fleet.c4`: views of the system, one drone, the simulator, what a
  run records, the weekend experiments, and a dynamic view of one GridPatch. CLI in `~/tools/likec4`:
  `~/tools/likec4/node_modules/.bin/likec4 start docs/diagrams/falcon_fleet` (validate: `... validate ...`).
  PNG export needs a Playwright browser download, not done.
- `sphera_ui.sh` is no longer in the main checkout: `reset_town.sh` and `queue.sh` in
  `~/falcon_fleet_runs/sphera_prior/` now point at this worktree's copy (backups `*.bak_20261231`).

### The weekend queue, in order

| # | Experiment | Runs | About | Question |
|---|---|---|---|---|
| 1 | Prior vs no prior (`queue.sh` as it is) | 100 | 18 h | Does a sighted landmark speed up the find? The ceiling for VLM guidance |
| 2 | Sharing on vs off, both with the prior | 100 | 18 h | Does sharing pay in search, not only in exploration? |
| 3 | More rounds of #1 | the rest | ~20 h | Tighter confidence on the prior |

About 5-6 runs an hour (flight up to 600 s, reset ~75 s), ~40 MB a run with frames; 287 GB free.

**Before starting:**
1. `queue.sh` knows only prior vs none: #2 needs an arm option (`--sharing off` in `run_fleet_sphera.sh`, the
   prior on in both arms) and its own run folder.
2. The GPU is free: Nadav's MP3D and ASCENT runs finished or paused.
3. The screen stays unlocked all weekend (the user's call): every reset and every 3-hourly Sphera restart clicks
   the GUI. If the screen locks or Sphera dies, the queue stops safely and closes Sphera.
4. Last start: `queue.sh ROUNDS "sunday 07:00"`. `touch STOP` in the queue folder ends after the current run.

**Watch out for:**
- The queue imports this worktree's code at every run: no edits here while it runs.
- Containers `it` and `robotican_dev` are the Sphera bridge (`run_fleet_sphera.sh` execs into them): never stop.
- Sphera flies at most 3 Roosters; the queue checks the spawns before every run.

Not this weekend: why the marking adds stuck events, a new scan with Target_Crew, the takeoff groundings, the
no-gain escape branch (`claude/fleet-no-gain-escape`, unpushed), message compression.

## 2026-12-30 evening — stuck fixes in the simulator; plan for Sphera on 31.12

Branch `daphna/falcon-fleet-sharing` at `747ecc64`. The stuck work below is **uncommitted** in this worktree (all
tests pass). No Sphera tonight: Nadav's MP3D run holds the GPU until ~02:00-04:00, and an ASCENT control run is
queued after it.

### The stuck fixes, measured in the scan simulator (5 targets x 20 seeds)

| Arm | Found /100 | Stuck events | s beside the Iskander |
|---|---|---|---|
| no fix | 90 | 388 | 9,544 |
| trail fix | 89 | 190 | 8,110 |
| trail + hysteresis + frame hold | 82 | 276 | 10,278 |
| the same + "seen nothing" marking (= worktree now) | 87 | 263 | 9,254 |
| the same without hysteresis | 87 | 263 | 9,254 |

- **Trail fix** (`fleet_state` trails, `grid_merge.merged(freed=...)`): each layer frees only the other drones'
  trails; a drone's own trail had freed the walls it grazed. Halves stuck events at the same finds. Keep.
- **Arrival hysteresis** (`ExplorerSettings.arrival_hysteresis_m`): no effect at all in the simulator, identical
  runs with it at 0.
- **Frame hold** (a view retires only after a depth frame taken from it): the likely cost; a drone whose yaw
  drifts past the 20 deg tolerance restarts the wait and ends up stuck. Arm `nohold` (marking without the hold)
  ran overnight: `/tmp/claude-1000/s/188017255111/scratchpad/trail_sim/all_nohold`, compare with `search_report`.
- **"Seen nothing" marking** (`FleetFalconStep.mark_unseen`, `_behind_a_return`): unknown cells a reached view
  still did not see, behind a nearer depth return, are planned as wall. Stops the pull into the Iskander's
  interior. Too-near depth (NaN) counts as a return: drones pressed into the vehicle see under 0.1 m.

### Tomorrow with Sphera, in order

1. **Pick the code** from the `nohold` result: trail fix alone, or trail fix + marking without the frame hold.
   Set it in this worktree, run the tests, commit only on approval.
2. **Check before the GPU:** Nadav's MP3D run and the queued ASCENT control run finished or paused.
3. **Short check of the stuck fixes (~1 h):** 4-5 runs on the targets that stuck most at the Iskander (Citizen,
   Soldier). Does the simulator gain show in Sphera: less time pinned beside the vehicle, fewer stuck events?
   If not, find out why before spending the day on the campaign.
4. **The paired prior campaign** (`~/falcon_fleet_runs/sphera_prior/queue.sh`): oracle prior vs none, same code,
   interleaved per round; ~5 runs an hour, so 3-4 rounds (30-40 runs) in a working day. Every run keeps frames
   for the VLM set.
5. The screen must stay unlocked while the queue runs: `reset_town.sh` clicks Sphera back to the spawns before
   every run, not only on the 3-hourly restart.

Not tomorrow: a new scan with Target_Crew (it is not in the current one), the takeoff groundings in the start
area, and the no-gain escape branch (`claude/fleet-no-gain-escape`, still unpushed).

## 2026-12-28 evening — streets search baseline running overnight; plan for a day without Sphera

Branch `daphna/falcon-fleet-sharing` at `6a603ca8` (pushed). Fix branch `claude/fleet-no-gain-escape` at
`003b5279` (local only, worktree `.claude/worktrees/fleet-no-gain-escape`). Journal: entry 052. Everything below
runs on PCN87653.

### Where things stand

**The scenario.** Outdoor object search in rooster-town-3's street grid: three Roosters, one target per run, a
run ends when anyone sees it (every drone hovers, `search_<id>.json`) or at 600 s. Box x -35..32, y -22..45 (GT
bridge frame, 67 x 67 m), config `fleet_sphera_town_3_streets_search_lean.yaml`.

- **Zones** (`config/sphera_town_3_zones.yaml`): five clusters ~30 m of street from the spawns, out of their
  sight. A: SA22 + Jeep / Soldier. B: Iskander / Soldier2 ("crew"). C: three crates / armed Enemy. D: Truck + Van /
  Citizen. E: crates + Jeep, no target (decoy). Plus the user's toilet in the bathroom yard. Sphera never saves
  spawned actors, so `run_fleet_sphera.sh --zones ... --target NAME` spawns all 15 before every run.
- **Detection is ground truth:** in the camera wedge, within 6 m, and no scan voxel on the line to the target's
  surface (`gt_sighting.py`, `scan_depth.segment_clear`). Each target has a `radius_m`: without it a person's own
  voxels blocked the line (check run 131809: R3 passed 0.8 m from the civilian unseen).
- **Scans:** `~/SpheraAssets/mapping/map_2026-12-28_12-06-57` (100 x 100 x 4 m, 0.1 m, empty) and
  `map_2026-12-28_13-07-51` (the same with the zone objects; the campaign's depth and sightings use this one).
- **Spawns** (Sphera state frame, saved 13:56): R1 (-0.64, 1.24), R2 (-9.51, -10.38), R3 (7.22, -10.58). The
  fleet flies from wherever Sphera puts the drone; the queue checks these before every run.

**Overnight campaign** (`~/falcon_fleet_runs/sphera_streets/`): nearest-frontier FALCON, lean sharing, scan
depth, 10 rounds x 5 targets (`queue.sh`), then rounds 11-20 (`queue2.sh`, chained by `chain.sh`); no run starts
after 07:30, then Sphera closes. Videos in rounds 1, 6, 11, 16. `progress.txt` is the log; `touch STOP` ends it
after the current run. First three: toilet found, armed man **not found in 600 s** (R2 dithered beside the
Iskander), soldier found. Pre-merge runs are in `old_code_9aa64c22/` and are not part of the baseline.

**The no-gain escape (`003b5279`, not flown yet).** Local FALCON kept handing out views 0.5-2 m apart at spots
the camera can never map (beside the bathroom yard wall for ~250 s, beside the Iskander, at the box edge); the
in-place limit only counts views within 0.4 m, so it never fired. Now: local targets that add under 2 m2 to the
drone's own map for 25 s get a disc around them blocked as destinations, and the next plan goes global. Offline
on today's logs it fires 20 times in 7,194 drone-seconds and cuts 337 s directly. Open: the disc's radius has no
cap (up to ~4 m beside the Iskander).

### Data for a day away from the PC

No access to PCN87653 tomorrow. After the campaign ends (07:30 at the latest) `tools/upload_drive.sh` puts
everything needed on **`gdrive:falcon_fleet_streets_search_20261229/`** (README.md there lists it): every run's
logs, the videos and labelled frames of the recorded rounds (`frames/<run>/labels.jsonl`: pose, and per zone
object its range, angle off axis, in-wedge and clear-line flags), the scan packed as bits (80 KB npz, loading
line in the README), the zones file, the config and this handoff. A preview (two runs' frames, the scan, this
file) is there already. `~/falcon_fleet_runs/sphera_streets/upload.log` says whether the full upload finished.

### Tomorrow without Sphera, in order

1. **Read the baseline** (~1 h). Write `falcon_fleet/search_report.py` (with tests) rather than a one-off script:
   per target, found within 600 s, time to find as a survival curve (runs at 600 s are censored, not failures),
   median and 90th percentile, metres flown until the find, who saw it and from where. Then where the time went:
   no-gain streaks (the rule above, replayed on the logs), stuck events, time spent beside each landmark. This is
   the number every later change is compared against. Input: `logs/` and `progress.txt` from Drive.
2. **A headless scan simulator** (the day's main build). FleetExplorers + a kinematic drone + depth from
   `scan_depth.render_depth` + `GtSighting` + the zones file, no ROS and no Sphera, faster than real time.
   Calibrate against the baseline: time-to-find per target should land near Sphera's. It then carries everything
   below: many seeds per change, the no-gain fix, the semantic prior, later the sharing arms. Reuse
   `tests/sim2d.py`'s `KinematicDrone` and the explorer test harness; the radio is `Radio(RadioSettings)`.
   The scan comes from the Drive npz: add a `VoxelScan` loader for it beside `scan_depth.load_scan` (which reads
   the 495 MB PLY that stays on the PC).
3. **The no-gain fix in the simulator:** cap the blocked disc (try 2-3 m), check it never closes a target's
   street, and measure time-to-find against the baseline on the same seeds.
4. **An oracle semantic prior, in the simulator.** Before any VLM: a perfect "landmark seen" signal (GT sighting
   of the zone's landmark objects) that discounts the cost of frontiers toward that landmark's zone, in
   `FleetFalconStep._nearest_frontier` and the local FALCON scoring. That's the ceiling for what VLM guidance can
   buy here. If the ceiling is small, the zones need stronger cues before the VLM is worth wiring.
5. **The VLM offline** (needs a GPU with qwen2.5vl; without one, write the prompt and the scoring and leave the
   run for the PC). An outdoor prompt version next to `frontier_views/scoring.py`'s indoor ones (qwen2.5vl:7b,
   Ollama at 127.0.0.1:11450 on the PC). Test set: `frames/` on Drive, already labelled (320 px source, scaled to
   426 x 260). Ask: does it name the landmark in view, and does it point toward the right zone for the target?
   320 px may be too small; if so, the next Sphera session saves full-resolution frames.
6. **Housekeeping:** entry 052 gets the search scenario, the radius bug, the campaign and the no-gain escape;
   push `claude/fleet-no-gain-escape` once it has a simulator result.

### To think through tomorrow: the HM3D/MP3D agent (RPT*) as Sphera's search

The point is the concepts, not the benchmark: Habitat's discrete steps, the 500-step budget, the STOP-within-0.1 m
rule, storeys and stairs and the 0.88 m camera all stay behind. What the agent knows how to do, and what each
becomes outdoors:

| Concept in `RPTSearchPolicy` (`core/planning/object_search/policy.py`) | Outdoors in Sphera |
|---|---|
| The VLM gives each frontier view a probability that the target lies that way (`frontier_views/scoring.py`) | Same question on a drone frame; the prompts say "indoor object search ... floor" and need an outdoor version |
| Regions (watershed rooms), labelled by an LLM, and an oracle that picks which region to search next (`rooms/`, `rpt_room_llm`) | Streets, yards and squares instead of rooms; a region's label comes from its landmarks (launcher, vehicles, crates), not a room type |
| Open-vocabulary detection + mask + depth to place the target, then close in and confirm with the VLM (`perception/vlm_confirm.py`) | The same chain; closing is a hover at standoff, not a STOP |
| Ground-truth perception mode: an instance-id image aligned with the RGB | The zone objects carry segmentation ids (200-214); worth asking whether Sphera can stream that image |

The seam: the policy takes an `ObjNavObservation` (RGB, metric depth, `AgentPose`, `CameraSpec`) and returns a
`NavigationCommand` (ENU waypoints, stop, final yaw). Everything below it (`DiscreteActionConverter`, the `ObjNavEnv`
contract, the Habitat envs) is benchmark machinery and is not needed: on a drone the waypoints go to FALCON's A* and
follower. No non-Habitat backend exists yet. What assumes a ground robot and has to be generalised, not patched:
`AgentPose.z` is the floor under the agent, the obstacle band is floor + 0.15 to floor + body height
(`observed_map.py:84`), the map is 80 m with "map exhausted" near its edge, and `filter_action` assumes planar
forward steps. `core` stays Python 3.8, NumPy-only, with no privileged scene geometry.

What can be done from home: a short design note (which concepts, which seam, what the drone version of "region" and
"close in" is), and reading the agent's code against it. Running it needs the PC (models, Sphera).

### Back at Sphera

Fly the no-gain fix (a few runs per target), record full-resolution frames for the VLM set, then the VLM-guided
search against this baseline, then the sharing arms on the better search.

### Watch out for

- Changing code in the campaign's checkout mid-campaign mixes code versions: the run script imports at each run.
- Stopping a run by hand: SIGINT does not reach `run_fleet_sphera.sh` started from the queue; SIGTERM the script
  itself and its exit trap lands the drones.
- Sphera is the user's desktop: the queue clicks through it between runs.
