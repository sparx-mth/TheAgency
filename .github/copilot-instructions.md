# Copilot instructions — SPARX Agency

You are writing code for an autonomous drone navigation stack. **Code from this repository flies
real aircraft.** A wrong number that flies is worse than a crash on the ground. Correctness and
honesty about what you verified matter more than finishing fast.

Read this whole file before your first edit. The constraints below are not style preferences — most
of them describe ways to write code that passes every local test and then kills a node in flight.

## What this is

The Python package is `sparx_agency` (~1100 modules): `core/` (pure algorithms), `tasks/`
(mission-level work), `robots/` (platforms), `demos/`, `tools/`. The core algorithms are
deliberately ROS-free so they can be tested without ROS. ROS lives only at the edges, and **two ROS
generations run at once**: ROS2 nodes under `tasks/*/ros2/` and `robots/`, and ROS1/Noetic inside
Docker under `tasks/planning/falcon/` and `tasks/planning/falcon_pegasus/`.

## Non-negotiables

- **English only** — in code, comments, docstrings, commit text and your replies. Never Hebrew.
- **Absolute imports from the repo root**: `from sparx_agency.core.planning... import ...`.
  Never `from core...`, never relative imports across packages.
- **Never run `git commit`, `git push`, `git stash`, or anything touching a remote.** Leave your
  work in the working tree. Version control belongs to the human.
- **Never run `rm -rf`, never install packages globally, never `sudo`.**
- **Never `pip install` anything to work around a missing import.** A missing import means you are
  using the wrong interpreter (see below), not that a dependency is absent.
- **Raise rather than silently falling back to a default.** Do not paper over a bad input with a
  plausible number.
- **No hardcoded absolute paths.** Use `pathlib` / `os.path.join` relative to the repo root.
- **Never commit model weights** (`*.pt`, `*.pth`, `*.onnx`, `*.engine`, `*.weights`). They are
  gitignored and built on the target device.
- **SRP.** One purpose per file, class and function. Split a file before ~300 lines; refactor
  functions over ~50. Do not group distinct algorithms into one file even when short.
- **Docstrings**: Google style. If a subdirectory has a `README.md`, it is the source of truth —
  read it before changing that code and update it in the same change.

## Interpreters — pick from the job, not from habit

| runtime | use it for | why not the others |
|---|---|---|
| `venv/bin/python` (3.12) | the pure-numpy algorithms and **every test you run** | `torch` here is installed but broken |
| `~/miniconda3/envs/<env>` | anything needing real model weights (`navdp`, …) | the venv cannot import torch |
| `/isaac-sim/python.sh` (container) | anything importing `omni` / `carb` / `pegasus.*` | Isaac ships its own Python |
| Python 3.8 (Noetic container) | the ROS1 nodes, which import `core/` | see the next section |

The directory is `venv/`, **not** `.venv/`. If a document tells you `.venv`, that document is stale.

## The constraint that breaks flights: `core/` must survive Python 3.8

The FALCON adapter imports `core` inside a container running **Python 3.8.10, numpy 1.17.4,
cv2 4.2.0 and no scipy**. Code that violates this passes every test on 3.12 and then fails at
*import* on the aircraft. This is the single most expensive mistake you can make here.

In `sparx_agency/core/`, never write:

- `@dataclass(slots=True)` — 3.10+, `TypeError` on 3.8.
- `match` / `case` — 3.10+, `SyntaxError` on 3.8.
- `X | Y` unions — 3.10+.
- Builtin generics `list[int]`, `tuple[float, float]`, `dict[str, Any]` — 3.9+, `TypeError` on 3.8
  **in any module without `from __future__ import annotations`**. That future import only defers
  *annotations*; a runtime type alias or `cast(list[int], ...)` still dies on 3.8. Use
  `typing.List`, `typing.Tuple`, `typing.Dict` for anything evaluated at runtime.

Also, a `core` module reachable from a FALCON import path must be **numpy-1.17-API and scipy-free**.
A module-scope `from scipy import ...` or a numpy-2-only API call passes every local test and kills
the node at startup. (`core/planning/planners/common/clearance_2d.py` is a hand-rolled distance
transform for exactly this reason.) scipy is acceptable only where the host alone owns the path:
`core/mapping/costmap/{distance_field,inflation,sdf}.py`, `core/mapping/topology/*`,
`core/localization/rgbd_odometry.py`.

**The same rules apply outside `core/`** to `tasks/planning/falcon_pegasus/link/` and `viz/`, which
rospy nodes import inside the Noetic container.

## Coordinate frames — do not mix them

- **Body FLU (REP-103): `x` forward, `y` left, `z` up.** This is the repo-wide navigation frame:
  `Pose2D`, `Path2D`, A*, the BEV grid, the waypoint followers, every VLA trajectory.
- **`X` left, `Y` up, `Z` forward** is local to `PotentialMapper._backproject` only. Never
  generalize it.
- Camera optical (OpenCV) is `x` right, `y` down, `z` forward — convert immediately on ingest.

Frame and unit errors are the class of bug that unit tests happily approve. State the frame in the
docstring of anything that takes or returns a pose, a path or a velocity.

## Where code goes

1. `sparx_agency/core/` — pure, ROS-free, drone-agnostic algorithms. No `rclpy`, no `rospy`, no
   environment specifics. **Prefer an existing library to writing an algorithm from scratch.**
   Note `core/planning/environment/` owns the map types (`Costmap2D`, `OccupancyGrid2D`,
   `VoxelGrid3D`) and `core/planning/interfaces/` owns the `BasePlanner` / `BaseTracker` protocols.
   `core/common/types/` is the shared vocabulary (`Pose2D`, `State3D`, `Trajectory`, …) — almost
   everything flows through it.
2. `sparx_agency/tasks/` — mission-level tasks composing `core`. ROS2 node wrappers live in each
   task's `ros2/` subdir. **Test rigs, harnesses, mocks and small tools go here**, beside what they
   test.
3. `sparx_agency/robots/` — platforms (`XTEND`, `ROBOTICAN`, `PEGASUS`, `SJTU`, `ASGARD`). Camera
   config, sensors, comms; adapters translate telemetry into the core types.
4. `sparx_agency/demos/` — large integrated demos for an audience. Do not create one unless asked.
5. `sparx_agency/tools/` — operator utilities belonging to no single task.

Registries (`*/registry.py`) are how behaviors, detectors, box trackers and VLAs plug in. Register
new implementations there. Two are scaffolding with no consumers — `SmootherRegistry` and
`TrackerRegistry` — so registering a tracker does **not** make it selectable; the FALCON follower
node picks its controller with an `if`/`elif`.

VLA layering is strict: the policy lives in `core/planning/vlas/<vla>/`, its tooling in
`tasks/planning/vlas/<vla>/`, the robot in `robots/<PLATFORM>/`. **A policy never names a robot; a
robot never names a policy.**

## Running tests

Run pytest **from the repo root, always by path**. There is no `conftest.py` and no pytest config;
the package is not pip-installed, so imports resolve only because pytest prepends the rootdir.

```
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 venv/bin/python -m pytest <path> -q
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is required — without it the ROS2 `launch_testing` plugin throws
during startup and eagerly imports every collected module.

**Verified baseline before you change anything** (measured on this machine, 2026-08-10):

- `pytest sparx_agency/core` with these three files ignored → **1414 passed, 7 failed, 2 skipped**.
  Ignore: `core/mapping/depth/clean_mask_test.py`,
  `core/mapping/depth/create_depth_mask_test.py`, `core/mapping/tests/test_ros_node_pointcloud.py`.
  Without the ignores the run dies during *collection*, not on a real failure — those three import
  `torch`, which is installed but broken in this venv.
- **All 7 failures are pre-existing** and all live in
  `core/mapping/costmap/tests/test_potential_mapper.py`. They are not yours. Do not "fix" them, do
  not delete them, and do not report them as your regressions unless you were explicitly asked to
  address them.
- Other suites: `pytest sparx_agency/tasks/planning/falcon` (the main one),
  `pytest sparx_agency/core/planning/vlas`, `pytest sparx_agency/tasks/planning/falcon_pegasus`.

If a suite you touched prints failures beyond that baseline, those are yours — fix the code.

## Definition of done

Your task is done when **all** of the following are true:

1. The behaviour asked for is implemented, with no `TODO`, no stub, and no unreached branch left as
   an exercise.
2. New code has tests that would **fail against the old behaviour**. A test that passes before and
   after your change tests nothing.
3. The relevant suite runs clean against the baseline above, and you paste the actual summary line.
4. Anything you touched still obeys the 3.8 rules if it lives under `core/` or the two Noetic
   directories.
5. The subdirectory `README.md`, if one exists, reflects what you changed.

## How to fail honestly

This matters more than anything else in this file.

- **Never weaken, skip, loosen or delete a test to make a suite go green.** If a test fails and you
  believe the test is wrong, stop and say so, with your reasoning. Do not adjust the assertion.
- **Never widen a tolerance** to make a numerical test pass.
- **Never report success you did not observe.** Paste the real command and the real summary line. If
  you could not run something, say which and why.
- If you are blocked, or the request conflicts with a rule in this file, **stop and explain** rather
  than guessing. A half-finished task with a clear blocker is far more useful than a plausible
  wrong one.
- If the task requires judgment about flight safety, frames, units or the 3.8 constraint and you are
  unsure, say so explicitly in your final report.

Your final message is read by a reviewer who will check your diff line by line. Make it easy: list
what you changed, why, what you ran, and what you are unsure about.
