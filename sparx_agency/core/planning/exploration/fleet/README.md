# Fleet sharing for cooperative FALCON

ROS-free building blocks that let several drones, each running its own planar
FALCON (`../falcon/`), explore together. Drones share compact facts only:
**never images or video**. The ROS2 transport and the per-drone FALCON node
are a later step (`tasks/planning/falcon_fleet/`, not written yet).

All positions are metres in one shared world frame. On Sphera that frame comes
for free: every drone's ground-truth pose (`/<ID>/sphera/state`) is global.

| Module | Holds |
|---|---|
| `messages.py` | Platform-neutral messages: `Capabilities`, `PoseReport`, `GridPatch`, `Intent`, `FailedViewpoint`, `Detection`, `RegionDone`, `Status` |
| `grid_merge.py` | `SharedGrid`: one 2.5D occupancy grid from every drone's latest layer; `changed_patch` sends only the changed box |
| `claims.py` | `ClaimBoard`: live peer targets (expire after `intent_ttl_s`), shared failed viewpoints, first-come yield rule |
| `detections.py` | `DetectionBoard`: one object per label within `merge_radius_m`, seen-by set, best confidence |
| `fleet_state.py` | `FleetState.ingest(message)`: the single entry a transport node calls |

## Merge rule

Each drone owns a layer it overwrites, so repeated or lost patches never
double-count evidence. Per cell: occupied when occupied votes ≥ free votes
(safety wins ties), otherwise free when anyone saw it free, otherwise unknown.
The grid's shape and origin are fixed for the whole mission, because the
planner's `FrontierMemory` cannot follow a moving grid.

## Wiring into the planner

```python
state.grid.apply(patch)                        # for each incoming GridPatch
planner.set_peer_constraints(state.claims.claimed(now), state.claims.peer_rejected(now))
planner.observe(state.grid.merged())
plan = planner.plan(...)
if state.claims.must_yield(my_intent, now):    # a peer claimed the spot first
    ...replan
```

`claimed` blocks a peer's target within its radius at any yaw; `peer_rejected`
blocks a viewpoint exactly like our own rejections (0.3 m, 20°). When every
frontier is claimed, the planner returns `no_useful_reachable_frontiers`: the
caller should wait for claims to expire rather than treat it as done.

`Capabilities` carries platform, camera FOV and range, flight height, speed
and body radius, so a mixed Rooster/EVO fleet can allocate by ability.

## Tests

```bash
/home/daphnaa/venvs/ros_py310/bin/python -m pytest sparx_agency/core/planning/exploration/fleet/tests
```

The planner hook tests are with the other FALCON tests in
`tasks/planning/objnav_benchmark_runtime/tests/test_falcon.py`; they need
`skimage`, so run them in the `objnav-habitat` environment.
