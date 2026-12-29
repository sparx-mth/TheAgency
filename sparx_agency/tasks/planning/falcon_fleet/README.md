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
