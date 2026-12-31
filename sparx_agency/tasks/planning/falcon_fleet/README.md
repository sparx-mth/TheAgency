# Cooperative FALCON on SJTU drones in Gazebo

Several SJTU drones in one Gazebo world, each running the planar FALCON port
(`core/planning/exploration/falcon/`) through `FleetExplorer`
(`core/planning/exploration/fleet/`), sharing occupancy patches, poses, claims,
failed viewpoints and status through one simulated radio. **No video or images
travel between drones.** This is the native-ROS2 path: no ROS1, no bridge, no
native HKUST FALCON.

```
/<dN>/odom, /<dN>/front_depth/depth/image_raw ──▶ falcon_fleet_node (dN) ──▶ /<dN>/cmd_vel, /<dN>/takeoff
                                                        │  ▲
                                         /fleet/out/dN  ▼  │  /fleet/in/dN
                                                  fleet_radio_node  (byte budget, loss, latency, counts)
```

| File | Role |
|---|---|
| `config/fleet_sjtu_hospital.yaml` | Drones and spawns, map area, depth range, explorer/FALCON/cost/follower/claims/radio settings |
| `config.py` | YAML to core settings (unknown keys are errors); `--sjtu-drones`, `--ids`, `--world` for the launcher |
| `ros_conversions.py` | Odometry, 32FC1 depth, CameraInfo, Twist; no rclpy import |
| `falcon_fleet_node.py` | One drone: takeoff gated on `/<dN>/state`, depth at `depth.rate_hz` paired with odom, `FleetExplorer.tick` at 10 Hz |
| `fleet_radio_node.py` | The only path between drones; logs bytes per sender and per message type |
| `metrics.py` | JSON-lines logs and `summary.json` (travel, known area, time to 80 % of final map, radio bytes) |
| `run_fleet_sjtu.sh` | World + radio + one node per drone for a fixed duration, then the summary |

## Setup (once)

The planner needs scipy, scikit-image and numba, which no ROS venv in this repo
has. A dedicated venv on the system Python 3.10 (ROS 2 Humble's), outside the repo:

```bash
/usr/bin/python3.10 -m venv ~/venvs/falcon_fleet
~/venvs/falcon_fleet/bin/pip install numpy==1.26.4 scipy==1.15.3 scikit-image==0.24.0 numba==0.60.0 \
    opencv-python-headless==4.10.0.84 requests==2.32.3 pyyaml==6.0.2 pytest==8.3.4
```

`rclpy` comes from `/opt/ros/humble` at run time, so do not install it in the venv.

## Run

```bash
export SJTU_PROJECT_DIR=/path/to/sjtu_project
./run_fleet_sjtu.sh --sharing on  --duration 600 --skip-build
./run_fleet_sjtu.sh --sharing off --duration 600 --skip-build
```

Each run writes `~/falcon_fleet_runs/<time>_sharing-<on|off>/`: `config.yaml`,
`drone_dN.jsonl`, `radio.jsonl`, one log per process and `summary.json`.
`--gui` shows Gazebo; drop `--skip-build` on a fresh `sjtu_project` checkout.

## Search report

For an object-search campaign (`progress.txt` plus `logs/<run>/`, as the Sphera queue writes them):

```bash
python -m sparx_agency.tasks.planning.falcon_fleet.search_report CAMPAIGN_DIR \
    --zones config/sphera_town_3_zones.yaml --json CAMPAIGN_DIR/search_report.json
```

Per target: found share, time to find as a Kaplan-Meier curve (unfound runs are censored at their end),
median and 90th percentile, fleet metres to the find, and who saw it from how far. Then where the search time
went: no-gain streaks (replayed from the logs, an estimate of the no-gain escape), stuck events, and time within
6 m of each zone landmark. Crashed runs are listed and left out.

## Scan simulator

The search without ROS or Sphera, about 5x faster than real time: the fleet code from the run's config, depth
ray cast through the packed Voxel Mapper scan (`scan_depth.load_packed_scan`), the same ground-truth sighting,
and a drone that answers commands like a Rooster under the shim (speed and yaw reach 0.95 and 0.98 of a held
command after a 0.5 s lag, measured on the 28.12 logs; a move into the scan's geometry is refused).

```bash
python -m sparx_agency.tasks.planning.falcon_fleet.scan_sim_run --scan scan_map_2026-12-28_13-07-51.npz \
    --zones config/sphera_town_3_zones.yaml --config config/fleet_sphera_town_3_streets_search_lean.yaml \
    --starts BASELINE_DIR --out OUT_DIR --seeds 20 [--targets Target_Crew,Toilet_2_2]
```

Seed k starts each drone where the baseline's k-th run of that target started, jittered by up to 0.2 m and
0.2 rad. `--first-seed K --seeds N` flies seeds K to K+N-1, to split one target across processes or resume a
campaign cut short (delete the cut run's folder first: a run never overwrites one). Output folders and `progress.txt` follow the Sphera queue's format, so `search_report` reads them the
same way. Depth renders at 1/4 scale with the map's stride set to 1: the same rays as Sphera's full frame at
stride 4. The odom z the explorer gets is the camera height, as the shim gives it.

### Oracle search prior

`--prior oracle` gives the search the landmark types of the target's zone (`zone:` in the zones file;
`with_target(..., prior=True)` writes them as `search.prior_labels`). A drone that sees one of them, within 15 m
and with a clear line through the scan, reports it once as a `landmark:<type>` Detection, which every drone hears
in every sharing arm. From then on a relocation counts frontiers within `prior_radius_m` (10 m) of any sighted
landmark as `prior_discount` (0.3) times as far (`core/.../fleet/search_prior.py`). `--prior-discount` and
`--prior-radius` override both. In the 29.12 sweep (discount 0.15/0.3/0.5 x radius 10/15/25 m, Soldier, Citizen
and Enemy, 20 seeds each) the radius mattered most: 10 m cut the mean restricted time-to-find (to 600 s) from
380 s to 228 s, 25 m only to 341 s. On fresh seeds 20-39 the 0.3 / 10 m prior found all 60 targets, against 47
without it, and cut that mean from 412 s to 220 s (log-rank p < 0.001 for each target). All of it is an upper
bound: the oracle never misses a landmark. The association is by type,
so the decoy zone E attracts the Jeep and crate searches too: a ceiling for what VLM guidance could buy, not
knowledge of where the target is. Local FALCON coverage is unchanged. Each run writes `landmarks_<id>.jsonl`.

In Sphera, `run_fleet_sphera.sh --zones ZONES --target NAME --prior` flies the same prior: the run's config
names the landmark types, and `falcon_fleet_node` (parameter `zones_file`) sights them through the scan with
the simulator's own code (`scan_sightings.py`: 15 m, clear line to within 3 m of the centre). `--keep-frames`
saves each camera's full-resolution frame every 2 s as `frames/<id>_<unix time>.jpg`, the clock of
`drone_<id>.jsonl`, for VLM tests.

## Results so far

See `docs/progress/entries/052-falcon-fleet-sharing.md`. In short: the loop
runs end to end with two drones in the hospital; one run per arm is not enough
to claim that sharing beats no sharing there.

## Things this run depends on, learned the hard way

* **Two drones need `<bodyName>` stripped from the plugin.** `plugin_drone.cpp`
  resolves it with `world->EntityByName`, so every plugin flew the first drone's
  body: both reported the same pose and fought over one altitude. The fleet
  launch path removes it (`fleet_spawn.without_body_name`).
* **Fast DDS between the root container and the host needs UDP.** With shared
  memory the host sees every topic and receives no data. The launcher sets
  `robots/SJTU/setup/fastdds_udp_only.xml` for the host nodes.
* **SJTU holds the last `cmd_vel`.** The node publishes a zero twist whenever it
  is not flying a target, and the explorer hovers for one tick before planning.
* Depth is used only while FLYING above 0.3 m and within 0.1 s of an odometry
  stamp; intrinsics come from `camera_info` at run time, never from a file.
