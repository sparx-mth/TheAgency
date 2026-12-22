# sjtu_internvla_n1 — InternVLA-N1 flying the SJTU Gazebo drone

InternVLA-N1 controls the SJTU warehouse drone in Gazebo, the **NavDP way**: the
policy answers with a body-frame trajectory, we anchor it in the world and fly it
as a route, and a separate follower tracks it into the drone's one control input.
Nothing here is N1-specific below the wire; swap the policy node for the NavDP one
and the follower would not notice.

**Everything runs on the CPU except the InternVLA-N1 network, which owns the GPU
(~8 GB) alone.** That is the whole design constraint, and it is now enforced
rather than assumed. Both ROS2 nodes are pure numpy with
`CUDA_VISIBLE_DEVICES=""`, and **Gazebo renders on the CPU** — `bringup_world.sh`
passes no `--gpus` and forces llvmpipe.

That last part is not a preference. Gazebo Classic has no GPU physics, but it
renders its camera sensors through OGRE, and with `--gpus all` that context
landed on the same card the server was holding at ~7.2 of 8.1 GB. Asking for a
GL context in the remaining ~900 MB **hard-locked the host** — twice. Software
rendering turned out to be *faster* here anyway, because it stops competing:
RGB went from 5.6–9.0 Hz to 12.5–14.9 Hz and depth from 4.0–5.0 to ~6.3 Hz on
this 32-thread box, with the card reading 13 MiB before the server starts.

`SJTU_SIM_GPU=1` gives the simulator the card back, for a machine with a second
GPU or no VLA resident. Do not set it on this one.

The opt-in [laptop demo](#record-the-laptop-demo) uses the **Intel iGPU**, not
the NVIDIA card, for Gazebo's GUI and camera rendering. It does not change the default.

## The chain

```
Gazebo — SJTU no_roof_small_warehouse (Docker, ROS2 Humble, domain 20, CPU)
  /simple_drone/front/image_raw        (RGB 600×600)
  /simple_drone/front_depth/.../image_raw (depth 32FC1 m)
  /simple_drone/odom                   (pose + body twist)
        │
        ▼   (host ROS2, CPU, CUDA hidden)
  n1_policy_node ──HTTP──►  InternVLA-N1 server  (GPU, conda `internnav`, ~8 GB)
   • InternVLAN1Policy.step(obs, LanguageGoal) → body-frame trajectory (T,≥2 FLU)
   • PlanCommitExecutor: anchor at the capture pose, commit ~half, re-infer
   • publishes /simple_drone/n1/trajectory   (nav_msgs/Path, world frame)
        │
        ▼   (host ROS2, CPU)
  trajectory_follower_node
   • PurePursuitTracker3D pursues the path → world-frame velocity
   • rotate world→body, clamp with the SJTU velocity adapter
   • DepthProximityBrake caps the FORWARD component on raw depth
   • refuses to command a capsized airframe at all
   • publishes /simple_drone/cmd_vel   (geometry_msgs/Twist, body FLU)
```

The route is drawn on the hospital's **own occupancy map** — ground truth built
from the world's collision meshes, not a flight — so a recording shows which
corridor the drone went down and which rooms it never entered. The same map is
also the yardstick: the recorder sweeps the camera's field of view across it and
reports **what share of the building's floor the flight has looked at**, which is
the only thing an exploration order can be scored on. See "The map the route is
drawn on" and "How much of the hospital did it see" below.

This is FALCON's `navdp_click_node → path → waypoint_follower_node` split, in
ROS2, with no ROS1 bridge because N1 is already ROS2.

## Where the trajectory actually comes from

InternVLA-N1's System 1 predicts a fan of candidate trajectories per call, which
`core/.../internvla_n1/trt/postprocess.mean_path` (upstream: `vln_utils.py::
traj_to_actions(..., use_discrate_action=False)`) integrates into one body-frame
XY curve — the *exact* shape NavDP emits. **That continuous curve is what this
stack flies.** It is `S1Output.trajectory`, carried to the HTTP response by the
`trajectory` patch in `tasks/planning/vlas/internvla_n1/upstream/` (see the README
there); `InternVLAN1Policy` reads it and prefers it over the discrete action.

Stock InternVLA-N1 discretizes that curve into a single VLN-CE action
(STOP / FORWARD / TURN_LEFT / TURN_RIGHT) and returns only that — which is why
the patch exists. **Apply the upstream patch and restart the model server**, or
the server emits no `trajectory` field and the policy falls back to the discrete
action (below).

On a **pure-S2 step** — a turn or a look-down, where the model genuinely emits
no curve — there is no continuous trajectory, so the policy renders that one
discrete action as a short followable body step
(`geometry.trajectory_from_action`): a forward action advances 0.25 m, a turn
places a waypoint one step ahead bent by **30°** — VLN-CE's own turn granularity,
and far enough off the nose to cross the follower's `stop_turn_rad`, so the
aircraft actually rotates instead of creeping 0.25 m sideways. The follower keeps
moving and the next S1 step returns to flying the curve.

In practice most steps are this fallback, for the reason set out in "What
decides between a curve and a discrete action" below: System 2 answers with an
arrow more often than with coordinates, and System 1 runs only on the
coordinate branch. A recording that shows `2 pts, 0.25 m` commitments
interleaved with `17 pts, 1.4 m` ones is the system working; the ratio between
them is the number worth watching, and it is drawn on the video.

## What decides between a curve and a discrete action

This is the question the deployment lives or dies on, and the answer is one
`if` in the model. `internvla_n1_policy.py::s2_step` ends:

```python
if bool(re.search(r'\d', self.llm_output)):   # the VLM wrote digits
    output.output_pixel  = <pixel goal>
    output.output_latent = self.model.generate_latents(...)   # -> System 1 runs
else:
    output.output_action = self.parse_actions(self.llm_output)  # -> no System 1
```

**System 1 never runs without a latent from System 2, and System 2 only makes a
latent when its text reply contains a number.** The prompt it is given asks for
exactly that:

> *"You are an autonomous navigation assistant. Your task is to `<instruction>`.
> Where should you go next to stay on track? Please output the next waypoint's
> coordinates in the image. Please output STOP when you have successfully
> completed the task."*

Its whole vocabulary for the other branch is `STOP`, `↑`, `←`, `→`, `↓`
(indices 0, 1, 2, 3, 5). So three observations that look like separate
mysteries are one mechanism:

* **Why so many turns?** Because System 2 replied `→→→→` instead of coordinates
  — four right-turns queued from one call. It does that when it cannot name a
  point in the current frame worth flying to: a wall filling the view, or a
  corridor it has to rotate into before anything navigable is visible.
* **Why is there only a pixel goal in forward flight?** Because the pixel goal
  *is* the forward branch. A coordinate reply means "fly to this point"; a
  turn, a look-down or a stop produces no pixel goal at all. The patched agent
  keeps the last goal alive on screen while System 1 flies toward it, which is
  why the ring is visible exactly during the forward legs.
* **Why does it say STOP so often?** It does not. Measured over 168 System-2
  replies, System 2 emitted a real `STOP` **zero** times. What the screen used
  to call STOP was action index **-1**, which the agent emits while a look-down
  is in progress and whenever System 1 returns an empty action list. It means
  "no decision this tick", not "the task is finished" — see the next section.

### The look-down is the prelude to every curve

The measurement that matters, over 168 System-2 replies in the hospital:

| System 2 replied | share |
|---|---:|
| pixel coordinates → **System 1 runs** | 30.4% |
| `↓` look-down | 32.7% |
| `→` / `←` / `↑` | 36.9% |
| `STOP` | **0%** |

and **92.7% of look-downs are immediately followed by coordinates**. `↓` is not
a failure or a stall: it is the trained prelude to a pixel goal, and it is very
nearly a promise of one. The model asks to tilt its camera down, then names the
waypoint.

Two consequences. First, this stack used to decode that `↓` as STOP and reset
the plan executor — **it braked the aircraft on the one step that precedes
every continuous trajectory**, which is about the worst possible place to put a
spurious stop. Second, the SJTU drone's camera is fixed, so the look-down is
never actually performed; the model gets the same forward frame again and
names a waypoint in it. That it still works 92.7% of the time is luck we are
living on, and it is the most promising thing left to improve — the airframe
does publish a downward camera on `/simple_drone/bottom/image_raw`.

### The look-down, performed

System 2 asks for a lower view before ~93% of its pixel goals, and computes
those coordinates **in that lower frame**. This airframe's camera is bolted
forward, so the stack used to hand it the same cruise-altitude frame and let it
name a waypoint in a view it believed was different.

It now **dips instead**, using the same forward camera from lower down — the
airframe does carry a downward camera, and it is deliberately not used: it looks
straight down, which is not the view the model was trained on either. The
sequence is: PATCH 6 puts a `look_down` flag on the wire (the action index
cannot carry it — the agent overwrites the look-down action with `-1`, which is
also what an empty System-1 list reports); the policy node asks the follower for
a 0.5 m altitude offset, waits until the aircraft is actually down at 0.70 m,
sends exactly that one frame, and clears the offset.

Two details that are load-bearing. The offset is **ramped**, not stepped —
a 0.5 m step puts the altitude error straight past `altitude_release_m` and the
follower drops out of route tracking to go up or down, turning every look-down
into a hover at each end. And the arrival test is **one-sided**: a symmetric
window goes true the instant the aircraft enters it, which sent the frame after
0.35 m of a 0.50 m dip.

Measured over a 110 s flight: four clean dips to 0.68–0.72 m, each returning to
the 1.20 m cruise, and the only ground contact is the landing.

### What a commitment costs, and how long it is allowed

Two settings decide whether the aircraft flies or waits, and both were wrong.

**`commit.fraction` is now 1.0.** NavDP's half-commitment exists because NavDP
re-infers at 3 Hz and its far half is extrapolation; InternVLA-N1 here needs
2.6–6.8 s per decision, so committing half a curve threw away the half the
aircraft had time to fly. Published routes went from 17 waypoints to **33** —
the whole prediction — and arc lengths from ~1.5 m to 2.5 m.

**The expiry deadline is now sized by the route.** A flat `max_commit_s` has to
be long enough for the longest curve, which makes it ten times too long for the
0.25 m step that is most commitments: one whose arrival never registers sits out
the whole ceiling. At `max_commit_s: 12` that was five twelve-second stalls in a
ninety-second flight. `expected_speed_mps` turns the deadline into
`arc / speed + commit_grace_s`, capped by `max_commit_s` — 2.6 s for a 0.25 m
step, 8.2 s for a 2.5 m curve.

And `follower.goal_tolerance_m` has to be small enough for arrival to *fire*:
`_reason` needs `peak_arc >= commit_arc - min(arrive_radius_m, 0.25 * commit_arc)`,
so on a 0.25 m route it needs 0.1875 m flown. A follower halting 0.10 m short
left 0.153 m and the commitment could only ever expire. It is 0.06 now.

Measured on the same 90 s atrium leg, cumulatively:

| | moving | ground track | replan reasons |
|---|---:|---:|---|
| half plan, flat 12 s deadline | 42% | 6.4 m | mostly *took too long* |
| full plan, route-sized deadline | 56% | 10.7 m | 17 flown / 4 expired |
| + arrival actually firing | **77%** | **10.8 m** | **23 flown / 2 expired** |

## Stop, look, think — and turn

Four things changed together, and they are one idea: **the aircraft should be
standing still whenever the model is deciding, and a decision to turn should
turn the aircraft.** That is the regime InternVLA-N1 was trained in — VLN-CE
takes every observation from a standstill, after the previous action has
finished — and none of it was true here.

### 1. The aircraft holds still while System 2 thinks

`policy_params.hold_to_think` (default on). The policy node publishes
`/simple_drone/n1/hold`; the follower stops translating and yawing, keeps its
altitude hold live, and the node waits until odometry says the aircraft has
actually **stopped** (`settle_speed_mps`, `settle_s`, with a timeout) before it
captures the frame.

Until this existed the aircraft flew through the whole of a 2.6–10 s System-2
call, which broke two things at once:

* the frame the model reasoned about was metres behind the aircraft by the time
  the answer arrived;
* the route was anchored at the pose that frame was taken from — that is what
  `PlanCommitExecutor.commit(traj, pose, now)` means — so a 3 m curve *began*
  behind the drone and the pursuit's first move was backwards along its own
  route.

It costs flight time and buys the only property the deployment is judged on: the
observation, the decision and the anchor are the same place. The hold stays on
through a look-down dip for the same reason — the model asked for a lower view
of *this* scene.

The node runs a `MultiThreadedExecutor` with `_tick` in its own mutually
exclusive callback group, because `_tick` blocks for seconds inside one HTTP
call and a single-threaded spin would freeze odometry and the status overlay for
the whole of it.

### 2. A discrete turn is flown as a rotation

`policy_params.discrete_turn_mode: rotate` (default; `crab` restores the old
behaviour for comparison). A TURN action carries no distance upstream —
`trajectory_to_discrete_actions_close_to_goal` advances `pos` only on a forward
action — so the node hands the follower an absolute heading on
`/simple_drone/n1/yaw_goal` and both run
`core/planning/vlas/common/turn_in_place.TurnInPlace` against the same
odometry: the follower for the yaw rate, the node to know when it may ask again.

Deliberately slow (`follower.turn.yaw_rate_deg_s: 20`), because the frame at the
end of the rotation is the entire reason the model asked, and this airframe yaws
by tilting — a fast turn arrives blurred and ringing, and the settle then has to
wait the ringing out anyway.

A System-1 curve **shorter than `commit.min_commit_m`** is treated the same way:
that is the model asking to pivot and look again, and flying 0.2 m of it creeps
the aircraft forward while the view barely changes.

### 3. Every System-1 step is a fresh curve (server PATCH 7)

`policy_params.sys1_continuous_only: true`. One System-1 pass produces one
prediction, and the agent renders it twice — as the curve and as the list of
0.25 m / 15 deg steps approximating it. Stock, it hands over the curve and then
queues those steps for the next three calls. A client flying the curve has
already covered that ground, so it flew the first metre of the same prediction
twice, and three quarters of its decisions carried no curve at all.

Measured before: **18 of 22 committed routes were 0.25 m stubs.** That is what
"I can barely see a trajectory on the map" looks like from the outside — and it
was never the model's fault.

Because the flag changes what `sys2_max_forward_step` counts (System-1 runs, not
executed action steps, each now a whole 1–2.5 m curve), it went 8 → 4.

**The flag only applies on the `/agent/init` that CREATES the agent.** Restart
the model server after changing it, or any intrinsic; the client now warns
instead of letting a stale agent look like a configured one.

### 4. A blocked aircraft looks somewhere else

`policy_params.blocked_escape_after` / `blocked_escape_deg`. The follower
publishes `/simple_drone/n1/blocked` when its depth reflex allows no forward
speed at all. After that many consecutive decisions asking to translate while
blocked, the node turns toward whichever half of the depth frame has more room
(`core/planning/safety/depth_proximity_brake.freer_side`) and hands the decision
straight back to the policy.

**Turning is only half of it.** Rotating on the spot does not free an aircraft
that is already inside its own stopping distance of a wall — the wall stays
inside the depth corridor across most of the arc, so every heading reads blocked.
Measured in the hospital with the rotation fix in and this half out: pinned
0.45–0.70 m from the office wall for a whole run, **thirteen rotations, zero
metres flown**. So a turn requested while hard-blocked **backs off first**
(`follower.escape`, the shared
`core/planning/recovery/escape_maneuver.EscapeManeuver`): brake, 0.5 m of
reverse, settle, then rotate.

The reverse is unguarded — there is no rear sensor on this airframe — and that
is acceptable for exactly one reason: it retraces ground the aircraft was
occupying seconds earlier, since the escape only fires after it has stopped
there. The sideways probe the manoeuvre also offers is switched **off**: the
depth corridor protects forward only, and a lateral probe next to a wall slides
toward a jamb nothing is watching.

This is a reflex, not a planner, and it exists because holding still to think
*created* the failure mode it fixes: a blocked aircraft asking from a stationary
frame gets the same answer for ever. Measured before any of this: seventy of a
ninety-second flight pinned 0.43 m from a wall, re-committing a 0.25 m forward
step every twelve seconds.

### 5. The goal is a place, not a pixel

System 2 names a **pixel in the frame it saw**. Redrawn at that coordinate on
every later frame it is a sticker: the aircraft turns, the scene slides past,
and the ring sits still -- so on screen the goal "never updates", however often
the model actually changes it. Measured over a 240 s run: the goal changed five
times and the marker moved zero times.

The policy node now back-projects it once, with the depth it was chosen against
and the pose it was chosen from
(`core/planning/vlas/common/pixel_geometry`), and publishes it as a **world
point** (`goal_world` in `/n1/info`). The recorder re-projects that into every
frame from the live pose, so the marker stays on the place the model chose,
crosses the image as the aircraft turns, and becomes an edge arrow when it
leaves the view. A goal with no usable depth is not placed at all -- an invented
range puts the marker somewhere the model never meant -- and falls back to the
old fixed coordinate, drawn dim and labelled.

It is drawn on the map as well, because the two views answer different
questions: the camera says whether the aircraft is *looking* at the goal, the
map says whether the route is *going* there.

### 6. The depth corridor follows the travel direction, not the nose

This tracker is holonomic, so "where the nose points" and "where the aircraft is
going" are different, and the brake was protecting the first. A drone crossing a
0.93 m doorway with its nose 15-25 deg off swings a nose-aligned corridor onto
the jamb and reads **blocked** while the path it is actually flying is clear --
measured on synthetic geometry at exactly the hospital's dimensions: nearest
0.72 m and a near-stop for the nose corridor, 4.0 m and full cruise for the
travel corridor, same frame.

`allowed_speed_along(depth, bearing)` sweeps the corridor along `atan2(vy, vx)`
and measures range **along that ray**. At a bearing of zero it is exactly the
old test. A bearing outside what the camera can see comes back `certified=False`
and is answered with the nose's number *and* capped, because a corridor nobody
has looked at holds no returns and "no returns" means "clear".

Two smaller things fell out of it: a pure sideways command used to skip the
brake entirely (`vx <= 0` is not "not moving" on a holonomic platform), and the
scale factor divided by `vx` rather than the speed, which over-braked anything
mostly lateral.

**What this does not fix, and cannot:** the airframe is 0.63 m wide and eighteen
of the hospital's twenty-six doorways are 0.93 m clear, so the route's own
lateral margin through one is **+-0.115 m**. A route that grazes a jamb closer
than that is refused correctly. What was a bug was the *approach angle* eating
into that budget on top of it.

### 7. "Blocked" no longer outlives the attempt

The reflex has an opinion only while the aircraft is translating. The flag was
set only there and never cleared, so once true it stayed true through every
hold, rotation and look-down that followed: measured across the five hospital
runs, `blocked` was reported for 4-18% of *settling* samples and up to 62% of
*turning* samples, none of which the brake had any opinion about. That is the
"BLOCKED settling" on screen -- a memory published as a state.

There are now two flags with two lifetimes: `_blocked` is live, published, and
expires (`follower.blocked_hold_s`); `_blocked_recent` is sticky and changes
only on a real evaluation, so the break-contact escape can still ask "could it
not fly the route it just gave up on?" after a hold. The policy node latches its
own copy across a commitment, which is the question its escape counter wants.

### 8. System 2 decides again after every curve

`policy_params.sys2_max_forward_step: 1`. This is how many System-1 steps the
agent plays out before asking System 2 again, and with `sys1_continuous_only`
on **every one of those steps is a whole curve flown to its end**. At 4 the
pixel goal was fixed across four of them.

Measured in one flight: a single goal drove five consecutive decisions over
which the aircraft flew 5.1 m and rotated **160°**, ending at a pose where that
pixel pointed nowhere in the frame — and System 1 dutifully produced a
trajectory from it. The route looked plausible on screen and went somewhere
meaningless, which is the worst kind of wrong.

At 1 the loop is: look, decide, fly the curve to its end, stop, **look again**.
Every trajectory is computed from a goal chosen at the pose the aircraft is
actually at. It costs a System-2 pass per curve — 3–8 s per 1–2 m.

### 9. The hard block was sized for a different camera

`brake.margin_m` and `brake.hard_block_d_m` came from the FALCON XTEND, whose
depth camera cannot see inside ~0.95 m: the brake had to stop the aircraft
before its own blind zone. **This camera's near clip is 0.10 m**
(`camera_front_depth_600x600.yaml`, `range_min_m`), so there is no blind zone,
and 0.70 m was simply an early stop.

It was also why the aircraft could not get through a door. The hospital's
openings are 0.96 m; passing one puts a jamb 0.40–0.50 m from the corridor
centre, and at 0.70 m that is a dead stop with the aircraft still short of the
threshold — measured stops at 0.56, 0.60, 0.65 and 0.70 m, none of them in
contact with anything, each one ending an entry. That is the "BLOCKED flying"
seen on screen with a perfectly good trajectory drawn on the map.

Re-sized from the stopping distance instead: 0.30 m/s with `brake_decel: 0.8`
and `react_s: 0.30` needs 0.15 m to stop, so `margin_m: 0.25` and
`hard_block_d_m: 0.35` — which leaves 0.25 m of air in front of the nose and
lets the aircraft creep past a jamb at 0.40 m instead of stopping dead at 0.70.

### 10. The commitment's clock started before the inference

`now` was read at the top of the tick, then the node blocked for **seconds**
inside one HTTP call, then stamped the commitment with that stale `now`. Every
deadline was therefore already part-spent at the moment the aircraft was handed
the route: a 2 m curve is allowed `arc / speed + grace` = 10.6 s, and seven of
those were gone before it started flying.

It stayed hidden while System 2 was asked once every four curves. Asking it
after **every** curve (fix 8 above) made it dominant: measured in the next
campaign, **19 m of route committed and 2.3 m of ground covered** — the routes
were right, the aircraft simply never got to fly them.

The pose is still correct (the aircraft is held and has not moved); only the
clock is wrong. `dry_run.py`'s `curve` scenario now thinks for 7 s like the real
thing and asserts the ratio: **7.8 m flown of 8.0 m committed**, against ~12%
before.

### And one bug the dry run found

`commit.expected_speed_mps` and `commit.commit_grace_s` were documented in the
binding YAML and **never read by the node**, so every commitment fell back to a
flat `max_commit_s` and sat out the full twelve seconds before it could be
replaced — the exact stalls the YAML comment claims those two knobs removed.
Found by `scripts/dry_run.py`, not by a flight.

## Before you spend a flight: `scripts/dry_run.py`

```bash
python3 -m sparx_agency.tasks.planning.sjtu_internvla_n1.scripts.dry_run
```

**`python3`, the system interpreter — not `.venv/bin/python`, whatever the habit
is elsewhere in this tree.** The nodes decode camera frames through `cv_bridge`,
an OS package compiled against numpy 1.x, and `.venv` pip-installs numpy 2 over
the top of it: the run dies inside `_on_rgb` with *"A module that was compiled
using NumPy 1.x cannot be run in NumPy 2.4.1"* and then aborts. `ros2 launch`
uses `python3` as well, so this is the interpreter a real flight runs on anyway.
Source ROS 2 first and put the repo root **in front of** what ROS put on
`PYTHONPATH`, not instead of it.

The two ROS2 nodes under test are the **real** ones. What is faked is everything
expensive: a kinematic drone that integrates `/cmd_vel` (with first-order lag,
so it coasts like the real airframe) and an HTTP server that answers from a
script with a deliberate multi-second delay. No Gazebo, no GPU, no model —
about ninety seconds for four scenarios:

| scenario | what it proves |
|---|---|
| `curve` | a 2 m curve is committed at the observed pose and flown to its end |
| `turn` | a TURN action rotates the aircraft and translates it 0.00 m |
| `blocked` | a wall it cannot pass produces a back-off **and** a rotation, not a stall |
| `lookdown` | the dip happens, from a standstill, and a curve follows |

Same discipline as `falcon_pegasus/stub/check.sh`. Use it before spending a
hospital run.

### Getting more curve and less action

`policy_params.sys2_max_forward_step` is the knob, and with
`sys1_continuous_only` on it counts System-1 *runs* rather than executed action
steps (see above); it is set to 4 here. Lower is more continuous and slower —
System 2 is ~98.5% of the per-decision budget.

The instruction is **not** the knob, which is worth saying because it is the
obvious guess. Counterbalanced A/B, same start pose every arm, order reversed
on the second pass, ~21 System-2 calls per arm:

| instruction | coordinate replies |
|---|---:|
| "explore the entire hospital, find every room, enter and exit every room" | 28.6% |
| "Walk forward down the corridor, pass the reception desk…" | 27.3% |
| "Go to the doorway ahead of you and stop in front of it." | 45.0% |
| "Head for the seating area on the far side of the room." | 27.3% |

The concrete-referent instruction trended higher, but at these counts the
difference is not significant (Fisher's exact against the other three pooled,
p ≈ 0.17). **An open-ended exploration order is not why the output is mostly
discrete.**

### Why the route is short and the aircraft keeps waiting

**Historical — this is the state of the stack BEFORE the four changes above, and
it is kept because it is the measurement that motivated them.** With
`sys1_continuous_only` and `hold_to_think` on, the 80% figure below goes to
zero: every commitment is a 33-point curve, and the stationary time is thinking
rather than waiting.

Measured off two recorded runs' bags (54 decisions, 2962 `cmd_vel` samples):

| published committed route | share |
|---|---:|
| 2 waypoints — the 0.25 m step rendered from a discrete action | **80%** |
| 17 waypoints — the committed half of a System 1 curve | 20% |

So four commitments in five are 0.25 m long, because that is what upstream's
`step_size` means by one forward action. Even a real curve is halved before it
flies, by `commit.fraction: 0.5`.

That has a second-order consequence that is easy to miss and was costing more
than the first: the pursuit's `slow_down_distance` defaulted to **1.0 m**, which
is longer than 80% of the routes, so the aircraft was inside the braking zone
for the *whole* of every action step and never exceeded 0.19 m/s against a
0.40 m/s cruise — measured mean while moving, 0.12 m/s. `slow_down_distance_m`
is now 0.15 and the command reaches full cruise.

**The aircraft is stationary about 43% of the time, and none of it is a STOP.**
It flies its 0.25 m in about a second and then waits for the next decision, and
System 2 takes 2.6–6.8 s to produce one. That is the honest shape of the
system: a 7B VLM on an 8 GB card is the clock. Raising the commanded speed
helped less than the arithmetic suggests (52% → 57% moving, 0.12 → 0.14 m/s)
because the airframe's own lag — 0.181 s delay, tau 0.51 s — means it barely
begins accelerating inside 0.25 m.

The levers, in order of effect: `commit.fraction` (fly more of each curve),
`sys2_max_forward_step` (more curves, fewer decisions per second), and
`policy_params.step_m` — though raising the last one makes the aircraft travel
further than the model asked for, which is a different thing from making it
follow the model better.

## -1 is not STOP

**Under the exploration order System 2 does emit real STOPs, often** — see
"Measured: five runs of the exploration order". The zero-STOP measurement below
was taken under the room-and-table instruction and is still true of it. Which
makes decoding the index correctly matter more, not less: with genuine index-0
STOPs now arriving, an idle -1 mistaken for one would abandon a route for the
same reason a real STOP ends a flight, and the two would be indistinguishable in
the log.

`INDEX_TO_ACTION.get(index, "STOP")` is the obvious way to decode an action, and
it is wrong here: it turns every index the map does not know — including the -1
the agent emits seventeen times in five flights — into a request to stop. This
stack used to act on that, resetting the plan executor and publishing an empty
route, so **a routine look-down abandoned a route the aircraft was halfway
through flying** and it braked for nothing.

`core/planning/vlas/internvla_n1/types.py` now names every index the agent can
emit (`NO_ACTION` -1, `LOOK_DOWN` 5) and `NON_TERMINAL_IDLE_INDICES` marks the
two that carry no motion and are not a stop. `InternVLAN1Policy.step` reports
them as `metadata["idle"]` with `stop=False`, and the policy node's rule is
**keep flying the current commitment** — the plan already in the air is still
the best one there is. Only index 0, System 2 literally answering `STOP`, resets
it.

`metadata["from_curve"]` says which producer each decision came from; the policy
node publishes it and a running `curve_share_pct` on `/simple_drone/n1/info`,
and the recorder draws both on the camera panel ("S1 CURVE" in green against
"action step" in orange). That number is how you read a recording and know what
you actually got.

## Layering (nothing here breaks it)

| layer | what | where |
|---|---|---|
| policy | wire contract + the body-frame trajectory | `core/planning/vlas/internvla_n1/` (`policy.py`, `geometry.py`, registered `"internvla_n1"`) |
| task | the ROS2 nodes, the follower glue | this package |
| robot | topics, camera intrinsics, actuation limits | `robots/SJTU/` + the binding YAML |

The policy never names SJTU and the SJTU robot layer never names N1; they meet in
`robots/SJTU/config/vla/internvla_n1.yaml`, which both nodes read via their
`config_file` parameter. The follower reuses the platform's own
`robots/SJTU/adapters/velocity_command.py` for the body-twist clamp, so the sign
and saturation logic lives once, next to the drone.

## Running it

```bash
export SJTU_PROJECT_DIR=~/GIT/sjtu_project   # the external sim checkout
export DISPLAY=:1                            # Gazebo Classic needs an X display

# one command: GPU preflight → Gazebo warehouse (CPU) → wait for N1 server (GPU)
#            → the two CPU nodes → takeoff → instruction
sparx_agency/tasks/planning/sjtu_internvla_n1/scripts/run_sjtu_n1.sh \
    no_roof_small_warehouse "go to the far shelves and stop"
```

The script **refuses to start unless the GPU is empty** (`check_gpu_free.py
--require-empty`), gives the card to N1, and pins everything else off it. It does
not vendor the simulator or the model server:

* **Gazebo** comes up via `robots/SJTU/setup/bringup_world.sh` (Docker, CPU). Set
  `START_SIM=0` to manage the world yourself in another terminal.
* **The InternVLA-N1 server** must be runnable on the GPU. The script waits for it
  at `127.0.0.1:8087`; start it yourself (conda env `internnav`) or hand the
  script `N1_SERVER_CMD='<command>'` to start it. `~/GIT/InternNav` is not assumed.

### Record the RTX 4090 presentation

This is **SJTU Hospital + InternVLA-N1**, not ZSON. The final edit plays the
accepted Hebrew speech, reveals both finals with measured latencies, then shows
the sensor view, pixel goal, route, map, bilingual footer and live head timings.
It is not a desktop capture: title holds are editorial, loading is omitted and
the flight is not scripted. No external screen recorder or Intel GPU is needed.
Use a recording you have permission to share. The accepted command is saved.

**Office prerequisites** (not installed by the scripts):

* Idle desktop RTX 4090 as GPU 0, `nvidia-smi`, at least 21 GiB free VRAM and
  26 GiB available host RAM at admission. These are guardrails, not measured peaks.
  Use a clean ROS domain, no existing SJTU world, inference job or server on 8087.
* Host ROS 2 Jazzy (`ROS_DISTRO` override), Docker, X display (`DISPLAY` must
  work even without gzclient), and the [SJTU setup](../../../robots/SJTU/README.md)
  built ahead of time at `SJTU_PROJECT_DIR` (default `~/GIT/sjtu_project`).
  Gazebo cameras render on CPU. Do not set `SJTU_SIM_GPU`, `SKIP_GPU_CHECK`,
  `N1_SERVER_CMD`, `CONFIG_FILE`, `INSTRUCTION` or `SUPERVISE` overrides.
* [Patched InternNav](../vlas/internvla_n1/upstream/README.md) at `INTERNNAV_HOME`
  (`~/trt/internnav/code`), local DualVLN shards and depth weights. `N1_PYTHON`
  (`~/miniconda3/envs/internnav/bin/python`) needs the patched server environment,
  BF16 CUDA Torch, FlashAttention 2, TensorRT and the [adapter build dependencies](../vlas/internvla_n1/trt/README.md).
  S2 uses the native autoregressive KV-cache path, **not** ordinary TensorRT.
  The laptop NF4 flag and host token offload are disabled. All three S1 engines
  must match the device, SM89 and exact TRT version. Never copy SM120 plans.
* [Offline speech assets](../../../core/audio/README.md) and CUDA-capable
  faster-whisper/CTranslate2 in `VOICE_PYTHON` (default `.venv/bin/python`).
  Whisper uses GPU 0, translation retains the existing command/CPU path, then
  the audio process exits before N1 loads. ALSA `arecord` for microphone input.
* System Python: OpenCV with FFV1, Pillow with libraqm, DejaVu Sans. FFmpeg
  with libx264/AAC and ffprobe on PATH. Allow at least 10 GiB per 90 s take;
  leave `BAG_IMAGES` off. The run folder is unique under `~/Videos/TheAgency`
  (or `SJTU_N1_LOG_DIR` as parent). Keep this folder outside the checkout.

From the repository root, use absolute paths for overrides and the command WAV:

```bash
demo=sparx_agency/tasks/planning/sjtu_internvla_n1/scripts
export N1_ENGINE_DIR="$HOME/trt/internnav/4090/sm89"
# For a missing, incompatible or unverified selection, build on this machine:
bash "$demo/prepare_4090.sh"
# Rehearse with one mono 16 kHz PCM16 command (omit the path for microphone):
RECORD_SECONDS=30 bash "$demo/run_sjtu_n1.sh" --demo-4090 /absolute/path/command.wav
# Optional measured schedule trial and full take:
N1_STEPS=auto RECORD_SECONDS=90 bash "$demo/run_sjtu_n1.sh" --demo-4090 /absolute/path/command.wav
```

Preparation profiles, exports, validates CPU parity and races gated plans in
`N1_ENGINE_DIR` (default `../vlas/internvla_n1/trt/engines/nvidiageforcertx_sm89`
relative to this package). Review `~/trt/internnav/4090/` and `n1_server.log`;
`precision_verified=False` requires investigation before claiming a precision.
The server exercises full-history S2 → S1 before starting the world. The watchdog
checks GPU ownership and memory until shutdown. Ctrl-C preserves raw artifacts;
only a completed timed run attempts the final edit.

**Quality first:** the default is ten flow steps, 32 candidates, FP32 conditioning,
unchanged history, VAD and safety filters. `N1_STEPS=auto` benchmarks the existing
step sweep on the selected engines against ten-step FP32 Torch (16 scenarios,
`steps.json`). Only eight may replace ten: passing action gates, mean endpoint
error ≤2 cm, mean relative trajectory error ≤2%, lower median and no worse p99.
A failed ten-step gate aborts. These are synthetic tests, not flight validation.
Repeat the same WAV and spawn; keep ten if the route or full-pipeline rate suffers.

**Rear-door workstation profile.** The office spawn faces its door. For an order
referring to a room *behind* the aircraft, the measured `mid_gallery_east` start
faces west. Portal 5 is at (6.53, -9.07); check odometry for the actual initial
heading, crossing and sustained occupancy of region 5. No such coordinates go
to the policy. Keep the same start for the baseline and candidate.

```bash
export SJTU_DRONE_SPAWN='5.30,-9.10,0.20,3.14159'
export PYTHONNOUSERSITE=1  # if user NumPy shadows the system ROS ABI
# Before opting in: compare both schedules to the original selected-plan runner.
python3 "$demo/check_gpu_free.py" --voice-budget 4090-cold && \
  CUDA_VISIBLE_DEVICES=0 "$N1_PYTHON" -m sparx_agency.tasks.planning.vlas.internvla_n1.trt.benchmark.resident \
  --engine-dir "$N1_ENGINE_DIR"
# Use a short, approved single-command WAV. Omit N1_PRESENTATION_WAV to play only the accepted segment.
export N1_PRESENTATION_WAV="$HOME/Downloads/hospital_command.wav"
N1_RESIDENT_S1=1 N1_CAPTURE_HZ=60 RECORD_SECONDS=70 N1_STEPS=auto \
  bash "$demo/run_sjtu_n1.sh" --demo-4090 "$N1_PRESENTATION_WAV"
```

Redeploy the updated upstream agent for the event-driven worker. With TRT 11.0.0.114
and this InternNav 0.3.0 checkout, `diffusers==0.33.1` with the documented FFN
multiplier and training-only gradient checkpointing disabled matches the weights.
Use `onnxconverter-common==1.14.0` in the conversion environment if 1.16 emits
invalid Cast types; still require full ONNX validation, the race and precision checks.
The optional same-request visual-prefill cache requires an external `generate_latents`
accepting `visual_features`; prewarm checks exact latent equality when present.

**Review:** `command.wav`, `voice.json`, `flight.mkv` (FFV1; 30 Hz target or opt-in 60),
`flight.mkv.json`, bag and logs remain beside `presentation.mkv` (lossless RGB/PCM)
and `presentation.mp4` (1080p H.264, 30 fps, AAC). The source file uses nominal
FPS; the edit follows the monotonic timeline, not the nominal clock. Inspect
distinct camera stamps separately from timer ticks. Head Hz on screen is the
reciprocal of smoothed call time, **not** calls per flight second. The edit requires a committed curve,
live TRT and S2 telemetry, sufficient duration, ≥13.5 recorded frames/s and ≥5
camera messages/s on average. This does not prove motion or task success. Inspect
the video for frozen frames, timing and goal alignment; check odometry, not planned
metres. To retry only the edit after a media failure:

```bash
/usr/bin/python3 "$demo/presentation.py" /absolute/path/to/take --seconds 90
```

#### Prompt for the office operator

> Check out `feat/4090-voice-demo-nadav` and follow “Record the RTX 4090
> presentation” in `sparx_agency/tasks/planning/sjtu_internvla_n1/README.md`.
> Work only in SJTU Hospital simulation. Verify the idle card, disk, ROS/Docker/X,
> patched InternNav, checkpoints, offline speech assets, CUDA audio, FlashAttention,
> TRT and video codecs. Respect active jobs; do not bypass checks. Stage missing
> prerequisites with approval where needed. Build or refresh the SM89 engines
> locally, inspect parity and precision evidence, and run the CPU dispatch test.
> Use an approved Hebrew WAV translating to “Enter the hospital room.” or ask
> for a microphone take, then reuse command.wav. Compare stock ten steps against
> auto on the same input, inspect the actual S2 goal, TRT curve and observed motion,
> and record the best validated 90 s take. Decode the entire MP4 and listen to
> the intro. Report absolute paths to the final and master, translation, selected
> engines, steps, quality gates, measured head timings, capture rate, free-memory
> minimum and any remaining bottleneck. Do not commit recordings or model artifacts.

### Record the laptop demo

From the repo root, on the prepared RTX 5070 Laptop + Intel UHD machine:

```bash
bash sparx_agency/tasks/planning/sjtu_internvla_n1/scripts/run_sjtu_n1.sh --demo-laptop
```

Start your desktop screen recorder **with microphone audio** before that command.
Speak once after the prompt, then pause. Keep the terminal, the Gazebo Classic
window and the **Hospital | drone camera and N1 trajectory** panel in the capture.
The terminal shows `[HEBREW ASR]:` as soon as the final is decoded, then
`[ENGLISH TRANSLATION]:`. The CPU audio process exits before loading the VLA.
Takeoff is confirmed before sending the translated instruction. Each new decision
prints `[SLOW HEAD -> FAST HEAD]:`: only a real TensorRT call with a continuous
curve gets the `S1 (TRT)` caption. Turns, look-down and STOP can be legitimate
Slow-Head-only decisions; neither motion nor room entry is scripted.
The initial pose is the surveyed `office_door` approach, facing the opening;
`SJTU_DRONE_SPAWN` may override it. No map-derived route is sent to either head.

Gazebo's yellow line and green endpoint show the **current committed route**, using
GUI-only markers (no collisions, nothing added to the model's sensor images).
The separate camera/map preview shows the pixel goal, committed route and track
even when the building occludes the drone in the external view. It keeps both final
captions on screen using the native ROS Python's Pillow, libraqm and DejaVu Sans.
Default duration
is 90 s; `RECORD_SECONDS=120` changes it. Append a mono 16 kHz PCM16 WAV path to
replay instead of using the mic. The printed run directory (under `~/Videos/TheAgency`
by default) contains `run.mp4` (camera, route and bilingual captions, **no microphone
audio**), `voice.json`, the bag and `memory.log`. Ctrl-C or a
completed timed run lands the simulated aircraft and releases the owned server and GUI.

This is **not a switch to waive the workstation guard**:

* Only a cold, local, loopback NF4 server, three selected compatible S1 plans and
  a separate Intel render node are allowed. The GUI container is unprivileged,
  capped at 8 GiB RAM and checks `glxinfo -B` before Gazebo opens. Neither
  `N1_SERVER_CMD`, `SKIP_GPU_CHECK=1` nor `SJTU_SIM_GPU=1` is supported here.
* The dedicated [serving adapter](../vlas/internvla_n1/serve/laptop.py) removes the
  superseded Torch S1 modules, keeps S2's learned latent queries, and moves just
  the **untied input-token lookup** (~1.02 GiB) to CPU. The vision/language
  transformer, decoder and logits stay on the RTX. No smaller model, shorter
  flight history or reduced denoising step count is substituted.
* Admission: 7,400 MiB free VRAM, no compute clients and 18 GiB available RAM
  before and after voice capture. With Torch's allocator capped, a real S2 prefill
  and latent generation over full history plus a look-down frame exercise all three
  S1 engines **before Gazebo**. On this laptop that test left 1,410 MiB free.
  Require at least 1,024 MiB free and 12 GiB available RAM after warmup. During
  bring-up/flight the watchdog checks only the owned compute PID is present and
  at least 512 MiB VRAM / 4 GiB RAM remain. These are safeguards, not a guarantee
  against unrelated workloads. Do not run Ollama inference, CUDA apps, or NVIDIA
  screen encoding alongside the demo. Use Intel or software video encoding.
* Uses the same local checkpoints/audio bundles as the workstation instructions.
  `N1_PYTHON`, `INTERNNAV_HOME`, `N1_ENGINE_DIR`, `VOICE_PYTHON`, `SJTU_PROJECT_DIR`
  and `DISPLAY` can point at their staged equivalents. Missing assets or an
  unsupported renderer are errors, never grounds to retry on the shared RTX.

**Verified on this laptop (2026-12-10, 90 s replay):** the spoken command translated
to “Enter the hospital room.” SJTU reported airborne at 1.20 m. After discrete
turns and a look-down, N1 reported pixel `[125, 367]` and a real TRT **33-point,
2.45 m plan**. The bag shows **1.12 m horizontal displacement** after that commit
and a peak commanded horizontal speed of 0.30 m/s; this does not establish room
entry. `gz marker -l` confirmed the line and endpoint. The 1280×548 captioned MP4
decoded through its final frames. The watchdog sampled at least **1,334 MiB free
on the RTX and 16,767 MiB available host RAM**. These measurements do not include
an external desktop recorder. No accuracy or FPS improvement is claimed.

### Hebrew voice: Hospital workstation smoke

`VOICE_INPUT=mic` or `VOICE_INPUT=/path/to/command.wav` replaces the typed order
for **one mission per run**. Speak after the prompt and pause. On the ground, the
[offline audio CLI](../../../core/audio/README.md) runs Silero → ivrit-ai Whisper
(Hebrew transcription) → `translate_he_to_en` (English). The audio process exits
before simulation starts. Only the **first final** is used, never a draft. No
speech, missing weights on a needed backend, failed translation or a 120 s
capture timeout aborts startup; there is no fallback to the default mission.

After prewarm and confirmed takeoff, the ROS sender publishes the final as a
`String` on `topics.instruction` from the binding YAML. The policy waits for it,
passes it as `LanguageGoal.instruction` on the RGB-D `/agent/internvla_n1/step`
request, and reports the decision on `topics.info`. The sender waits for **that
exact text** in a decision (45 s limit); a matching recorder is not a receipt.
Only N1 and its existing depth-braked follower produce routes and velocities.
Supervisor and typed orders are mutually exclusive with voice. This is not a
continuous cockpit mic or an emergency-stop interface.

**8 GB laptop: no live run under this workstation profile.** Inspection on 2026-12-10: RTX 5070 Laptop (SM120),
8,151 MiB total, 95 MiB used, **7,614 MiB free** via `nvidia-smi` (free excludes
driver reservations), no compute clients; `/proc/meminfo` reported **21.9 GiB
available / 30.9 GiB total**. The disk inventory is not a runtime measurement:

| Component | Evidence and budget |
|---|---|
| Slow + Fast | Four local DualVLN shards, 16.77 GB BF16 on disk, plus the 99 MB depth backbone. `~/trt/internnav/REPORT.md` measured **7.36 GiB** after an NF4 S2 + TRT S1 cycle (5.95 GiB at S2 load; 0.31 GiB for S1 engines/contexts). The live Torch-S1 server was observed around 7.2 GB; neither number is a worst-case bound. Reserve **9 GiB free VRAM** for the NF4 run. |
| Speech + MT | Whisper snapshot `model.bin` 1.51 GiB; staged Qwen2.5-3B CT2 INT8 `model.bin` 2.88 GiB. CPU-only together: **9.86 GiB peak RSS** (`/usr/bin/time`, one synthetic Hospital WAV with neural MT); zero CUDA allocations. A GPU Whisper alongside N1 would add roughly 1.5 GiB just for FP16 weights before workspace; it is not launched. |
| Scene + host | Headless Hospital, **llvmpipe**, no `--gpus`; render buffers, physics, ROS and recording use host RAM. Conservative *allowances*, not measured RSS: 16 GiB for checkpoint/load staging + 6 GiB for scene/rendering/nodes + 4 GiB reserve = **26 GiB MemAvailable**. Running audio concurrently would bring this planning budget to ~36 GiB. Staging it first avoids summing the two peaks. No swap is counted. |

The three **Fast Head plans are local**, selected by `selected.json` under
`../vlas/internvla_n1/trt/engines/nvidiageforcertx_sm120/` (230.4 MiB total;
vision FP16, condition FP32, denoise FP16; sidecars: RTX 5070 Laptop, TRT
11.1.0.106). The **ordinary workstation server** uses Torch S1 `generate_traj`
and an autoregressive NF4 S2; the dedicated laptop server instead selects these
S1 engines. There is no missing S2 plan to download. For target-specific builds see
the [S1 adapter and runbook](../vlas/internvla_n1/trt/README.md) and
[numpy TRT runtime](../../../core/planning/vlas/internvla_n1/trt/README.md).
Do not copy laptop plans to a different GPU/TRT build. Audio has its own process
and replaceable transcription/text-translation interfaces; neither was converted.

**Workstation prerequisites:** local GPU 0 for N1 alone, a working X display,
Docker/SJTU image and prebuilt external sim checkout, host Jazzy with its native
`cv_bridge`, the offline `hebrew-asr` environment and complete local Whisper/MT
bundles ([staging paths](../../../core/audio/README.md#text-api-and-model-staging)).
For live capture also install ALSA `arecord`; for replay supply mono 16 kHz PCM16.
Use the [patched InternNav checkout](../vlas/internvla_n1/upstream/README.md) with
`checkpoints/InternVLA-N1-DualVLN/` and `checkpoints/depth_anything_v2_metric_hypersim_vits.pth`.
Start with **no existing N1 server, SJTU world or active mission**. From the Agency repo root,
in Bash (adjust checkout/interpreter paths if staged elsewhere):

```bash
task=sparx_agency/tasks/planning/sjtu_internvla_n1
export SJTU_PROJECT_DIR="$HOME/GIT/sjtu_project" INTERNNAV_HOME="$HOME/trt/internnav/code"
export N1_PYTHON="$HOME/miniconda3/envs/internnav/bin/python" VOICE_PYTHON="$PWD/.venv/bin/python"
export N1_SERVER_CMD='cd "$INTERNNAV_HOME" && exec "$N1_PYTHON" scripts/eval/start_server.py --host 127.0.0.1 --port 8087'
export ROS_DISTRO=jazzy ROS_DOMAIN_ID=20 DISPLAY="${DISPLAY:-:1}"
export SJTU_SIM_GPU=0 SUPERVISE=0 KILL_STALE_NODES=0

# Read-only. The launcher repeats this before and after voice capture.
python3 "$task/scripts/check_gpu_free.py" --voice-budget
VOICE_INPUT=mic RECORD=1 RECORD_SECONDS=90 bash "$task/scripts/run_sjtu_n1.sh" hospital
# Replay instead: replace VOICE_INPUT=mic above with VOICE_INPUT=/absolute/path/command.wav.
```

The launcher sets `INTERNVLA_N1_4BIT=1 CUDA_VISIBLE_DEVICES=0` for the server it
starts; do not override these in `N1_SERVER_CMD` or pass `--config`. Voice mode
refuses to adopt a server of unknown precision. Prewarm must initialise and reset
the agent. With the weights now resident, the last check requires **3 GiB VRAM
and 10 GiB RAM still free** for first-step activations, the scene and reserve.
Do not bypass a failed memory check. In `${SJTU_N1_LOG_DIR:-/tmp/sjtu_n1}/nodes.log`,
look for the English instruction followed by `committed #... [curve]`. Check the
recorded `/simple_drone/cmd_vel` and odometry for movement. A pure S2 turn, HTTP
200 or just a published transcript is **not** evidence that S1 flew a curve.
The launcher lands and stops the nodes, but leaves the server and world up;
stop both before a new cold voice smoke.

**Without Gazebo, Docker or CUDA:** the test reuses the kinematic drone, real
policy/follower and the HTTP payload format. A mock S2 only returns a mock S1
curve for the expected English; the test checks that no earlier default route
was dispatched and that a real follower Twist moves the fake drone. The DDS graph
is isolated and the control topic remapped. To include real ASR + MT, from the
repo root (omit `N1_VOICE_SMOKE_WAV` for the weight-free case):

```bash
source /opt/ros/jazzy/setup.bash
export VOICE_PYTHON="$PWD/.venv/bin/python" N1_VOICE_SMOKE_WAV=/absolute/path/command.wav
export N1_VOICE_SMOKE_EXPECTED='Enter the hospital room.'  # exact English for this recording
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES='' /usr/bin/python3 -m pytest -q -s \
  sparx_agency/tasks/planning/sjtu_internvla_n1/tests/test_voice_dispatch.py
```

Verify the split at any time:

```bash
python3 sparx_agency/tasks/planning/sjtu_internvla_n1/scripts/check_gpu_free.py \
        --allow internnav --allow python     # only N1 may hold the card
nvidia-smi                                    # everything else is CPU
```

### Pre-warm the agent before a campaign

```bash
python3 -m sparx_agency.tasks.planning.sjtu_internvla_n1.scripts.prewarm_server
```

The server loads its checkpoint lazily, on the first `/agent/init` — 27 s here.
Doing it inside a recording spends the flight clock on it, and it used to do
worse: the policy node asks for the agent at start-up *and* again from any
`step()` that finds itself uninitialised, on another thread, so a **cold** server
got two init requests and built two agents. On an 8 GB card the second checkpoint
load is a `torch.OutOfMemoryError` twenty-seven seconds in, after which the
server answers nothing and the recording is five minutes of a motionless
aircraft. The race is fixed — `init_agent` is serialised in
`core/planning/vlas/internvla_n1/client.py`, and its default model name is now
the one InternNav actually registers — but paying the load before the clock
starts is still the right way round.

**Pre-warm with the flight's own settings or not at all**, which is the whole
reason this is a script rather than a `curl`. The agent is built once, from the
`model_settings` of the init that created it; an agent created with the server's
640x480 / fx 585 defaults will fly a 600x600 / fx 390.6 aircraft perfectly
happily, projecting every pixel goal through the wrong camera. The script reads
the same binding YAML through the same node method the flight uses.

Redirect the drone mid-flight:

```bash
ros2 topic pub --once /simple_drone/navigation/instruction std_msgs/msg/String \
    "{data: 'turn around and go back to the door'}"
```

### Running the nodes alone

With the world and the server already up, and `ROS_DOMAIN_ID`/`RMW_IMPLEMENTATION`
matching the sim (domain 20, and the DDS profile of "Middleware" below):

```bash
ros2 launch sparx_agency/tasks/planning/sjtu_internvla_n1/launch/sjtu_internvla_n1.launch.py
```

## Recording a run

```bash
# hospital world, the exploration order, recording on. Ctrl-C to stop, or set a duration.
sparx_agency/tasks/planning/sjtu_internvla_n1/scripts/record_run.sh
RECORD_SECONDS=180 sparx_agency/tasks/planning/sjtu_internvla_n1/scripts/record_run.sh \
    hospital "Go to the nurses station and stop in front of the desk."
```

With no second argument it flies the binding YAML's `default_instruction`, which
is now the exploration order (see "How much of the hospital did it see").

It produces two artifacts and prints the measured S1/S2 FPS and coverage at the
end:

* **an MP4** — a two-panel video: the **drone camera on the left** (with the
  instruction, the action, the System-2 pixel goal and the System-1/System-2 FPS
  drawn on) and **N1's route top-down on the right** (the committed route in
  yellow, the speculative tail in orange, the trail it has flown in green, and
  **the floor the camera has looked at washed in blue** under all of it, with
  the percentage in the banner). The top-down view is the honest way to show a
  *drone's* route — an aircraft flies at camera height, so a ground path
  projects to the horizon in first person and only reads clearly from above.
  Written with OpenCV's `mp4v` encoder, so no system `ffmpeg` is needed.
* **a rosbag** — every relevant topic, for replay and offline analysis.

The rendering is ROS-free (`recording.py` for the camera panel, `top_down.py`
and `map_backdrop.py` for the route on the map) and testable; see the format
without any of the stack:

```bash
python -m sparx_agency.tasks.planning.sjtu_internvla_n1.scripts.demo_recording \
    --output /tmp/sjtu_n1/demo.mp4 --seconds 12
```

Adding the recorder to a manual bring-up takes three launch arguments, not one:

```bash
ros2 launch .../sjtu_internvla_n1.launch.py record:=true \
    record_output:=/tmp/sjtu_n1/run.mp4 record_seconds:=90.0
```

`record_seconds` is the one that matters and the one that is easy to miss: the
recorder closes its own file at that deadline, which is what makes the MP4
playable even when the shutdown does not go to plan. It must be written with a
decimal point — the parameter is a DOUBLE, and `record_seconds:=90` is parsed as
an INTEGER and rejected before the node starts. `0.0` records until stopped.

## FPS: System 1 and System 2

The two systems run at very different rates, and the split is the point of the
design — System 1 is the small, fast trajectory policy; System 2 is the 7B VLM.

**Live:** the `trajectory` patch to the InternNav agent also times each system
(`s1_ms`/`s2_ms` in the response). The policy node turns them into a smoothed
rate, publishes them on `/simple_drone/n1/info`, draws them on the recorded
video, and logs a line every 5 s:

```
[n1_policy_node] N1 FPS  System1=22.8 Hz  System2=1.4 Hz  (action=MOVE_FORWARD)
```

**Measured (this machine, `~/trt/internnav/REPORT.md`, RTX 5070 Laptop, sm_120):**

| | before | after (TensorRT S1) |
|---|---:|---:|
| **System 1 alone** | 6.77 Hz (p50 147.6 ms) | **22.99 Hz** (p50 43.4 ms) |
| **Whole dual-system pipeline** | 1.36 Hz (734.5 ms/decision) | **1.41 Hz** (707.9 ms/decision) |

System 2 is **~98.5% of every decision's time** and, because it is autoregressive
(a Qwen2.5-VL-7B behind a KV cache) and 16.6 GB at bf16, it is deliberately *not*
TensorRT-converted — so making System 1 3.4× faster moved the whole pipeline only
1.04× (the Amdahl ceiling with System 1 free is 1.05×). Cadence: System 2 fires
once every `sys2_max_forward_step` (8) System-1 steps, so per control decision
System 1 runs ~0.25× and System 2 ~0.125×.

> The live number reflects whatever the running server actually uses. If it
> serves the torch System 1, expect ~6–7 Hz; the 22.99 Hz is the TensorRT S1 from
> the optimization workspace. Either way the pipeline is System-2-bound at ~1.4 Hz.

## The map the route is drawn on

`robots/SJTU/maps/hospital.{pgm,yaml,npz}` — a 544x1182 grid at 5 cm, origin
(-13.60, -36.10), in **the same world frame `/simple_drone/odom` reports**. It is
built by `tasks/mapping/gazebo_world_occupancy` straight from `hospital.world`:
every model's collision mesh is transformed into the world, clipped to the
0.30-2.00 m band the drone can hit, and rasterised. It is therefore *ground
truth*, not an explored map — there are no unknown cells and nothing depends on
having flown anywhere first, which is what makes it usable as a backdrop from
the first frame of the first recording.

Validated against the live simulator: 100.00% of back-projected depth returns
land within one cell of an occupied cell, median distance 0.000 m, and it is not
mirrored, shifted, rotated or scaled. Rebuild it with the command in
`robots/SJTU/maps/README.md`.

## How much of the hospital did it see

The instruction this deployment now flies by default is an **exploration order**:

> *"Explore the entire hospital. Enter every room you pass, look around inside to
> see what is in it, then come back out into the corridor and go on to the next
> room."*

The objection that kept it out before is still true and worth restating: there is
no state at which that order is satisfied, so a run under it cannot be scored
pass or fail the way *"enter the room, find the table, stop"* could. What changed
is that the run is now **measured**. The recorder reports

```
[n1_run_recorder_node] N1 COVERAGE  23.4% seen (267 of 1140 m2)
```

every ten seconds, and once more as `N1 COVERAGE FINAL` when it closes the video.
That number is the run summary's last line, the campaign's `seen=` field, and
`campaign_report.py`'s `seen%` column.

### What the number is

`core/planning/exploration/visibility_coverage.VisibilityCoverage`. From every
pose the aircraft holds, the camera's horizontal field of view is swept across
**the same ground-truth map the route is drawn on** — 525 rays over 75.046°,
sampled every half cell out to the depth camera's 10 m far clip — and every free
cell a ray reaches before a wall stops it is marked. The mark is permanent: the
number only goes up.

The denominator is the map's **largest enclosed free region**: 1139.9 m² of
hospital floor. Not all free space, and this is the part that decides whether the
percentage means anything. The map was computed from collision meshes, so it has
free cells *outside* the outer wall (197 m² of open world, which runs off the
edge of the grid) and inside every closed cupboard, wardrobe and elevator car
(seventy small sealed voids). Counting the outside would deflate every run by a
sixth; counting the voids would cap the best possible run below 100 % and read as
a plateau. Excluding the components that touch the grid border drops the first;
taking the largest of what remains drops the second.

Cost, measured here: 0.23 s to build the denominator at start-up, **1.8 ms per
pose** folded in at 5 Hz, and 4 ms of extra rendering per frame at 10 Hz. It runs
in the **recorder**, not the policy node — the flight loop is synchronous and
timing-critical, and nothing that merely watches a flight belongs inside it.

### What the number is not

* **Seen, not visited.** A room looked into from its doorway counts; a corridor
  flown down blind would not. That is deliberate and it is the opposite of
  `tools/campaign_monitor/coverage.py`, which marks the one-metre cell the
  aircraft *was in* and aggregates over a whole campaign. The two answer
  different questions; they now at least share one flood fill
  (`core/planning/environment/grid_regions`) so their denominators cannot drift.
* **A plan-view proxy.** The wedge is horizontal. The vertical field of view, the
  aircraft's altitude and the height of what it is looking over are not modelled,
  and because the map is built over the 0.30–2.00 m band a desk occludes like a
  wall. Read it as *"the share of the floor that has passed through the camera's
  bearing and range window with nothing in between"*.
* **Not a claim that the room was understood.** Nothing here inspects the frame.
  The percentage says the camera had a clear line to the floor, not that
  InternVLA-N1 made anything of it.
* **Not comparable across campaigns with a different map.** The denominator is
  the map's; rebuild the map over a different height band and every number moves.
  The floor area is printed beside the percentage for exactly this reason.

Turn it off, or retune it, under `recorder.coverage` in the binding YAML. With no
map configured there is no building to divide by, and the recorder says so once
and carries on.

## The two reflexes, and why they exist

Neither is optional in this world, and both were added after a recording proved
the point.

**The depth brake.** N1 decides *where* to go; nothing in this stack decides
whether the way is clear, and unlike `falcon_sjtu` there is no map in the
control loop. `core/planning/safety/depth_proximity_brake` takes the minimum
depth inside the corridor the airframe sweeps and turns it into an allowed
forward speed; the follower clamps only the forward component with it, so the
aircraft can still slide and climb out of trouble. Tuned under `brake:` in the
binding YAML.

**The capsize guard.** The SJTU plugin thrusts along body z. Past about 35
degrees of roll or pitch it cannot climb, translate or yaw — while still
reporting `FLYING` and a healthy 30 Hz of odometry. Every command is silently
ignored and **no topic says so**. Measured here: an aircraft that clipped the
reception desk lay at roll -83 degrees for the rest of a 60 s recording while
the policy cheerfully committed sixteen routes to it and the follower published
a twist on every axis. `/simple_drone/reset` does **not** right it; only
restarting the world does. The follower now reads attitude off odom, stops
commanding, and logs `CAPSIZED` — which is also what `record_campaign.sh` greps
for to fail a run.

## Recording a campaign: five areas, five recordings

All the commands below are written from the repo root.

```bash
sparx_agency/tasks/planning/sjtu_internvla_n1/scripts/record_campaign.sh   # 5 areas, 60 s each
SCRIPTS=sparx_agency/tasks/planning/sjtu_internvla_n1/scripts
$SCRIPTS/record_campaign.sh 90 atrium south_hall   # 90 s each, two named areas
REPEAT=4 $SCRIPTS/record_campaign.sh               # four passes over the five areas
REPEAT=0 $SCRIPTS/record_campaign.sh               # keep cycling until stopped
REPEAT=5 $SCRIPTS/record_campaign.sh 300 atrium    # FIVE runs of one prompt, 5 min each
```

**`REPEAT` multiplies by the number of areas, not by one.** `REPEAT=5` with no
area named is five passes over the five default areas — twenty-five runs. Name
one area for the five-recordings-of-one-prompt shape, which is the last line
above and the one the exploration order is flown as.

`REPEAT=0` is the unattended mode: as one recording ends the next begins, world
restart and ferry included, until the script is killed.

Every run is hermetic: **the world is restarted**, the aircraft is ferried above
the interior walls to the area, and only then does the policy get the
instruction. The restart is not tidiness — a capsized airframe cannot be
recovered any other way, so without it one bad contact poisons every subsequent
recording.

The areas are in `config/hospital_areas.yaml`, one per part of the building,
each carrying the clearance **measured off the occupancy map** rather than
guessed:

| area | (x, y) | clearance |
|---|---|---|
| `atrium` | (-0.09, 11.84) | 4.11 m |
| `north_wing` | (-0.09, 14.04) | 3.01 m |
| `reception` | (1.07, 2.08) | 1.54 m |
| `east_wards` | (8.47, -7.28) | 1.75 m |
| `south_hall` | (-1.61, -27.96) | 1.85 m |

The campaign's default instruction is the exploration order, which is true from
any of them — so a bare `record_campaign.sh` is now a coherent thing to run. It
was not before: the default was the room-and-table order, which had been sited
and measured for `office_door` alone and was false of every area in the default
list.

```bash
$SCRIPTS/goto_area.py --list                          # what is available
$SCRIPTS/goto_area.py atrium                          # ferry there, by hand
.venv/bin/python $SCRIPTS/area_clearance.py           # re-measure them
.venv/bin/python $SCRIPTS/area_clearance.py --propose # pick fresh ones off the map
```

`goto_area.py` climbs to 4.5 m first — above the 3 m interior walls, which this
world has no ceiling over — crosses under a plain world-frame P controller, and
descends. Explicitly **not** the plugin's own position mode: `pid_controller.cpp`
clamps a setpoint to the controller's `Limit`, which for `Position XY` is 5, so
the aircraft flies confidently to y = 5.00 and hovers there for ever with healthy
odometry and no error anywhere. It is a ferry, not a planner, it confirms takeoff
and aborts rather than descending below wall height if it could not cross, and it
must never run while the follower is up: both publish `cmd_vel`.

## What ten flights into a room that was never in view taught

Two campaigns of five runs each, same instruction, and the drone entered the
room twice -- both times by accident. The investigation that followed found one
siting error of mine and three real defects, in that order of importance.

### The door the camera showed was a closed panel

The first start pose was chosen *because* the drone's camera plainly showed a
door on its right. It is a **closed door**: clearance 0.05 m on the flight-band
map. The office block's north side has exactly two openings this airframe can
pass -- x = −2.85 and x = +2.75, both 0.96 m -- and from that pose the nearer
one lay at **92° to the right**, outside a 75° camera.

So the instruction was true of the room and false of everything the model could
see. It turned right, aimed at the door-shaped thing, and hit a wall; five runs
in a row. **Verify a start pose against the occupancy map, not only against the
picture** -- a rendered door is not an opening.

`config/hospital_areas.yaml` now records, per area, the opening, the table, the
stand-off and the route's bottleneck, all measured.

### The map most of this was judged on was the wrong height band

`robots/SJTU/maps/hospital.yaml` is built over **0.30–2.00 m** -- everything a
drone at 1.2 m *could* hit. For deciding what it can fly *through*, that counts
desks and chair seats it flies over as walls. Rebuild it for the band around the
cruise altitude before drawing conclusions:

```bash
.venv/bin/python -m sparx_agency.tasks.mapping.gazebo_world_occupancy.build_map \
    --world $SJTU_PROJECT_DIR/sjtu_drone/hospital.world --output-dir /tmp/band \
    --name hospital_band --z-min 0.85 --z-max 1.55 \
    --search-path $SJTU_PROJECT_DIR/aws-robomaker-hospital-world/models \
    --search-path $SJTU_PROJECT_DIR/aws-robomaker-hospital-world/fuel_models
```

Over the two office bays: **71%** of the floor is flyable at 1.20 m, **45%** at
0.70 m. Which leads directly to the next one.

### The look-down was flying the aircraft into the furniture

The dip was 0.5 m, 1.20 → 0.70 m. The desks are 0.75 m tall. So every look-down
took the aircraft out of the band it can navigate in and down among the
furniture, to take a frame it then climbed away from — and the model was not
asking for a descent in the first place. Upstream's own prompt says it in as
many words: *"you need to TILT DOWN (↓) by 30 degrees then output the next
waypoint's coordinates"*. A translation is not a rotation, and this airframe's
camera is fixed, so the dip is a proxy and a poor one. It is now 0.25 m with a
hard floor at `look_down_min_altitude_m`, and can be set to 0 to send the cruise
frame unchanged.

### The dip never arrived, and the config said why it would

`altitude_offset_rate_m_s: 0.35` against `altitude_kp: 1.2`. A proportional hold
tracks a ramp with a steady-state error of `rate / kp` = **0.29 m**, which is
83% of `altitude_release_m` (0.35) before the plant's 0.18 s delay and 0.5 s lag
are counted. So the aircraft overshot the ramping command, the follower called
`altitude lost`, climbed against its own ramp, and the descent stalled around
0.82 m: **"look-down: never reached 0.70 m" appeared in all five runs, three
times in some.** The comment beside that knob claimed the opposite. Now 0.20 /
1.6 = 0.125 m of lag.

### And the room is genuinely tight

The widest flyable line from the spine to either AdjTable bottlenecks at
**0.90 m** for a 0.63 m airframe: ±0.13 m of margin. `cruise_speed` went 0.40 →
0.30 (the plant travels 0.2 m before it responds to a command at 0.40) and
`lookahead_m` 0.8 → 0.5 (pure pursuit cuts the inside of a turn by about
`lookahead² / 8r`, which is 0.08 m at 0.8 and 0.03 m at 0.5). No reflex can give
back margin the building does not have.

## Measured: five runs, one instruction

`REPEAT=5 record_campaign.sh 240 office_door`, hospital, 2026-08-26, with all of
the above in. Instruction: *"There is a room to your right. Enter it, go to the
center of the room, find the table and stop near the table."*

| run | routes | curve% | route m | moved m | turns | escapes | closest to the table |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 21 | 100 | 25.5 | 13.2 | 17 | 3 | 5.90 m |
| 2 | 16 | 100 | 17.8 | 12.1 | 4 | 1 | **1.68 m — stopped at the desk** |
| 3 | 7 | 100 | 9.5 | 5.4 | 45 | 1 | 7.19 m |
| 4 | 24 | 100 | 21.7 | 14.2 | 6 | 2 | 3.13 m |
| 5 | 16 | 100 | 18.9 | 7.7 | 11 | 7 | 7.34 m |

**84 decisions, 84 curves, zero action steps.** Against the same stack before
these changes: 18 of 22 commitments were 0.25 m stubs and one run spent seventy
of ninety seconds pinned against a wall.

Run 2 flew the instruction: east along the spine, right through the bay's only
doorway at (2.70, −0.20), south to 1.68 m from the AdjTable, then STOP. The
other four did not, and they failed in four different ways — one spent the run
rotating (45 turns), one hit the bay's north wall repeatedly (7 escapes), two
wandered west. That spread across identical starts is the answer to "it is not
deterministic": the **stack** is now repeatable and the **policy** is not.

## Measured: five runs of the exploration order

`REPEAT=5 record_campaign.sh 300 atrium`, hospital, 2026-08-27, five minutes
each, every run starting from the same atrium pose with the world restarted
between them. Instruction: the exploration order above.

| run | verdict | routes | curve% | route m | moved m | turns | **seen** |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | FLEW | 9 | 100 | 20.1 | 18.6 | 21 | **15.7%** |
| 2 | STOPPED | 9 | 100 | 17.5 | 13.6 | 5 | 10.8% |
| 3 | STOPPED | 8 | 100 | 16.7 | 15.9 | 6 | 10.0% |
| 4 | STOPPED | 10 | 100 | 19.3 | 13.7 | 14 | 10.9% |
| 5 | STOPPED | 7 | 100 | 15.1 | 13.7 | 7 | 9.1% |

**43 decisions, 43 curves, zero action steps.** No capsize, no blocked-forward
escape, five playable videos and five readable bags. The stack did what it is
supposed to do in all five.

### The model declares the hospital explored after about a tenth of it

Four of the five ended `STOPPED`, and this is the number the whole measurement
was added to be able to see:

| run | first `STOP` | seen at that moment | seen at the end |
|---|---:|---:|---:|
| 2 | 209 s | 10.8% | 10.8% |
| 3 | 199 s | 10.0% | 10.0% |
| 4 | 292 s | 10.9% | 10.9% |
| 5 | 141 s | 9.1% | 9.1% |

**Coverage froze at the first STOP in every case, to the cell.** System 2 says
the task is finished somewhere between a tenth and a ninth of the building, the
policy node correctly honours it — index 0 is the one index that resets the plan
executor — and the remaining one to three minutes of each recording add nothing.
Run 1 is the outlier that never stopped, and it is also the only one past 15%.

This is worth putting beside the earlier measurement under the room-and-table
order, which found **zero** real STOPs in 168 System-2 replies. Both are true.
An instruction with a stopping condition the model cannot yet satisfy never
produces one; an instruction with no stopping condition at all produces one
early and often. That is a property of the policy, not of this stack, and it is
the first thing to attack if these runs are to get past 15%: the ceiling is not
the aircraft, the depth brake or the commitment discipline — none of them fired.

The obvious levers, none of them tried yet: an instruction that makes stopping
expensive ("do not stop until you have been in every room"), suppressing STOP
client-side under an exploration order, or driving the model with a frontier —
`core/planning/exploration/frontier.py` and the coverage mask are both right
there, and "the nearest unwashed room" is a concrete referent, which is the one
thing System 2 reliably answers with coordinates about.

## The medium-horizon suite: six graded tasks, network only

The two measurements above are the two ends of a gap nothing has been flown in.
The room-and-table order — concrete, ~12 m, one door, one named object — worked
five times out of five as an experiment and once out of five as a task. The
exploration order — unbounded, no stopping state — reached about a tenth of the
building and declared itself finished. **Neither says where the policy stops
coping.** `scripts/record_medium_horizon.sh` is six tasks between them, each one
step further along a single axis, flown with the supervisor off and with
`stop_restart_after: 0`, so what is being measured is the network.

```bash
./sparx_agency/tasks/planning/sjtu_internvla_n1/scripts/record_medium_horizon.sh      # all six, 3 passes
./sparx_agency/tasks/planning/sjtu_internvla_n1/scripts/record_medium_horizon.sh t4   # one task
```

| # | task | start | route | the step up | scored by |
|---|---|---|---:|---|---|
| 1 | `t1_leg` | `west_leg_north` | 16.6 m | distance alone: no door, no turn, one crossroads to ignore | reaches y ≤ −22.0 in the corridor |
| 2 | `t2_turn` | `east_leg` | 8.5 m | a turn at a landmark, then one 1.40 m door | enters *the south-east room (2)* |
| 3 | `t3_deep` | `east_leg` | 19.9 m | a sub-goal that does not exist until past the door | reaches y ≥ −13.0 inside that room |
| 4 | `t4_choice` | `south_gallery` | 8.3 m | choosing between two doorways on what is behind them | enters *the south-west room (2)*, not *(1)* |
| 5 | `t5_both` | `south_gallery` | 17.4 m | leaving a room and going into a second | enters both, in that order, with a corridor decision between |
| 6 | `t6_far` | `mid_gallery_east` | 29.1 m | two rooms 26 m apart, with a 180° reversal | enters *the west room* then *the east room* |

Every task runs on 1.40–1.50 m ward doors and 2.5–2.9 m corridors. That is
deliberate: the 0.90 m small-room doors are the one thing this policy has never
crossed in two campaigns, and a suite that breaks on door width measures door
width, not horizon.

### The four start poses were measured before anything flew there

`office_door` cost ten flights because it was chosen from a camera image and the
door in that image was a closed panel. The four areas this suite adds are in
`config/hospital_areas.yaml` with the same ground truth `office_door` now
carries, plus the bearings — signed off the boresight, the camera being 75°, so
anything past ±37.5° is not in the picture:

* **`west_leg_north`** (−5.00, −6.00, −90°) — the longest doorless straight line
  in the building, walls at x = −6.5 and −3.5 the whole way, one crossroads at
  y = −8.6, and the end of it visible dead ahead at 16.6 m.
* **`east_leg`** (5.00, −16.50, −90°) — 6.7 m of tunnel with the door 12.8° to
  the **left** at 6.8 m. The east wall carries exactly one opening and then runs
  solid; the mirrored west leg carries two, 0.40 m apart, which is why the turn
  is tested here and the choice is tested there.
* **`south_gallery`** (−1.00, −24.50, 180°) — the only frame in this bilaterally
  symmetric building holding two doorways whose rooms differ. Measured from the
  pose: ward door at −14.3°, lounge door at +5.2°, and *through them*, in line of
  sight, a refrigerator 8.3 m dead ahead, a kitchen cabinet at +6.7°, a hospital
  curtain at −15.3°. The choice the instruction asks for is visible before the
  aircraft moves — otherwise task 4 would be a coin toss.
* **`mid_gallery_east`** (5.30, −9.10, 180°) — the west room door 11.8 m dead
  ahead and in line of sight over the mop cart that stands mid-corridor; the east
  room door 1.2 m *behind*, which is why the second half of task 6 has to be
  remembered rather than seen.

**The 0.40 m pier.** The two doors at `south_gallery` are separated by 0.40 m of
wall at y = −23.85…−24.25. A route aimed at the midpoint is a strike, not a
doorway. Count a contact there as a task result — the aircraft answering "both"
— not as an infrastructure failure.

### Why `stop_restart_after` must be 0 for this

The STOP-latch recovery is the right behaviour for a long survey and the wrong
one here. The room-and-table baseline these six are compared against was flown
before it existed, and a latched episode the node silently restarts is a horizon
result quietly erased. The runner refuses to start until it is 0 and says how to
put it back. Everything else in the policy node is unchanged from that baseline,
so the comparison is clean.

## The exploration supervisor: one small order at a time

`supervise:=true`, or `SUPERVISE=1` on any of the run scripts. It is the layer
above System 1 and System 2, and **the flight loop does not know it exists** —
its entire interface is the instruction topic the policy node already re-reads
on every decision.

### Why

The measurement above. Under one open-ended order the policy saw 9–16 % of the
building and four runs in five stopped themselves part-way through, because it
is not built to hold a goal with no state at which it is satisfied. It is built
to fly to a thing it can see. So the supervisor holds the goal and hands down
only what the policy is good at, one at a time:

| mission | order it produces |
|---|---|
| `scan_area` | *turn on the spot and look all around this room* |
| `enter_room` | *go through the open doorway on your right and stop inside the room beyond it* |
| `exit_room` | *leave this room through the open doorway and stop in the corridor outside* |
| `traverse` | *keep flying along the corridor ahead of you to the next open area* |

`STOP` then changes meaning, and that is the point. It stops being the end of
the flight and becomes the policy saying *this* one is done — a claim it is far
better placed to make. It is still only a **hint**: geometry decides. The
aircraft is inside the room or it is not.

### What this reuses, and what it does not

Worth stating plainly, because the tree already holds a topology package and the
question "did you write a second one" is the right one to ask.

**Reused.** `core/common/types/semantics.Portal2D` **is** the portal type here —
`exploration.region_map.Portal` subclasses it and adds one field, `between`,
which is the pair of regions the opening joins and the one thing that type has
no room for. Everything else (the centre pose, the outward `normal_yaw`, the
clear width) is inherited, so a doorway found by this decomposition is directly
usable by `EnterPortalBehavior`, `ExploreRoomBehavior` and
`behaviors/interfaces/context.py`, all of which already speak that vocabulary.
The `normal_yaw` is computed for exactly that reason. The connected-component
labelling is `core/planning/environment/grid_regions`, shared with the mission
sampler and both coverage tools.

**Not reused, with reasons.**

* `core/mapping/topology/room_separation.separate_rooms` takes **doors as an
  input** (`DoorInfo`: position, size, orientation, from a detector) and cuts a
  Voronoi *graph* with them. We have no door detector — finding the doors is the
  hard half, and the two-band trick is what does it. It also returns a cut graph,
  where a supervisor needs per-cell area labels to answer "which room am I in"
  from a pose. So this **produces** what that function **consumes**; if a door
  detector ever lands, feeding it is the natural next step.
* `core/mapping/topology/voronoi.extract_voronoi_graph` builds a sparse
  navigation skeleton. A useful thing, and not this thing: the supervisor plans
  over areas and openings, not over a graph of free-space centrelines. It also
  needs scipy and networkx, which the runtime path here deliberately avoids.
* `core/common/types/semantics.Region2D` is the abstract shape of `Region` —
  string ids, `boundary: Any`, everything else in `tags`. Nothing consumes it.
  Adopting it would mean stringly-typed ids indexing an integer label grid on
  every pose lookup, with the name, kind and area a supervisor reads every tick
  buried in a dict. The divergence is documented at the class.
* `EnterPortalBehavior` / `ExploreRoomBehavior` are the closest prior art to two
  of the four missions and emit **waypoints for a planner**. There is no planner
  in this loop — the planner is a 7B VLM and the interface is an English
  sentence. Their approach-then-cross geometry is still the right idea and is
  the reason portals carry a normal.

### The building, from two height bands

The supervisor plans over `robots/SJTU/maps/hospital_regions.{yaml,npz}` —
**20 rooms, 7 corridor stretches, 33 portals**, none of it hand-drawn.

The trick is to ask the building where its doors are by looking above them. At
flight height every doorway stands open, so the floor is one blob and no amount
of eroding separates the rooms — measured here, shrinking it by 0.70 m still
left a single 532 m² component, because these wards open onto the spine through
metre-wide gaps rather than through doors. Sliced at **2.10–2.40 m** instead,
every opening is closed by its own lintel and the rooms fall apart into
connected components on their own. The doorways are exactly where the two bands
disagree, and they come out at 0.90 m and 1.45 m — the widths this building
actually has.

Corridors are the exception and always will be: they have no doors between them,
so no slice separates them. Where one stretch ends and the next begins is a
judgement, and it is recorded as seven named `--corridor-band` arguments in the
rebuild command in `robots/SJTU/maps/README.md`.

**The names are meant to be edited.** They are generated from where each region
sits, which is honest and unambiguous and knows nothing about what a room is
for. They are handed to the policy verbatim inside "you are in ...", so
improving them improves the flight; the YAML is the place, and re-running the
builder overwrites it.

### The three-part instruction

```
explore this hospital floor and look inside every room.
You have looked inside 3 of its 20 rooms.
You are in the middle spine.
Go through the open doorway on your right and stop inside the room beyond it.
```

It is a **fragment**, and has to be. The server substitutes with
`value.replace('<instruction>.', instruction)`, so it continues "Your task is to
…" and the full stop it replaces is consumed — a briefing starting "We started
at the corridor" becomes "Your task is to We started at the corridor". It also
stays short: eight history images already dominate that context, System 2
measured 0.2–0.4 Hz here, and part one is a count that gets rewritten rather
than a list that grows.

**Parts one and two are switches, because they are the experiment.** The
decomposition is what is certainly worth having; the narrative may well be inert,
since the policy is fine-tuned on brief imperatives and may simply ignore it.
`NARRATIVE=full | no_progress | no_location | goal_only` runs the arms against
the same supervisor rather than a second implementation of it.

### Giving up, and giving up for good

A policy that cannot get through a door will not start being able to, and the
first live run proved both halves of this: two `enter_room` missions were given
up on after 75 s, correctly, and the aircraft moved on. Every mission has a
timeout, a deferral, and a ceiling of attempts after which the target is retired
for the rest of the flight — without the ceiling the deferral only paces a loop
instead of ending it, and the survey can never report itself finished.

Three loops were found and closed this way, each of which looks exactly like
working from outside:

* **in and out of the same doorway**, because a room whose far corner is
  occluded never reaches the scanned threshold, so every entry succeeds and is
  re-chosen — found in simulation at a mission every four seconds;
* **the same area re-scanned for ever**, because a scan that ended for want of
  anything more to see was immediately eligible again — found in simulation;
* **the same scan completed over and over by the policy's own `STOP`** — found
  in the first live flight, eight identical completions on one room in ninety
  seconds with the aircraft parked in its doorway. A scan is now *accepted*
  however it ended, which is not the same as reaching the threshold.

### When nothing is changing, back off

An aircraft wedged against a jamb gets the same frame and returns the same
answer for ever — holding still to think makes that deadlock *deterministic*,
which is a property this stack already knew about. The depth reflex answers "is
the way ahead blocked right now"; it cannot answer "has anything changed in the
last half minute", and that is the one that catches a drone stuck in a corridor
its own depth reads as clear.

So the supervisor watches for a mission that has run `nudge_after_s` without the
aircraft moving `nudge_min_move_m`, and publishes on
`/simple_drone/n1/nudge_back`. The follower runs **the manoeuvre it already
owns** for the depth reflex — `core/planning/recovery/escape_maneuver`: brake, a
bounded reverse over ground the aircraft was occupying seconds ago, settle. A
second trigger, not a second escape. The whole change to the follower is a
subscriber and eight lines.

The stall test measures a *window*, not the gap since the last anchor: an
aircraft travelling steadily only re-anchors every `nudge_min_move_m`, so between
anchors it looks motionless and the first version nudged it mid-flight.

### Reading a supervised run

`nodes.log` carries one line per decision and one per outcome:

```
MISSION scan_area -> look around the atrium | in_corridor | 0/20 rooms, 2.8% seen
INSTRUCTION explore this hospital floor and look inside every room. ...
MISSION enter_room: given up (enter the north-west room (2))
```

and the run summary adds the mission count, the rooms cleared and whether the
survey finished. `/simple_drone/n1/mission` carries the same as JSON.

### Rebuilding the decomposition

Two commands, both in `robots/SJTU/maps/README.md`: build the 2.10–2.40 m band
with `build_map`, then `build_regions` with the corridor bands. It writes a
preview PNG; **look at it**. A decomposition that is wrong is wrong in a way
that reads as a plausible building.

## Measured: five supervised runs, five different starts

`SUPERVISE=1 record_campaign.sh 420 atrium north_wing reception east_wards south_hall`,
hospital, 2026-08-27, seven minutes each, `mission_timeout_s: 150`,
`max_attempts: 5`, nudges on.

| run | start | missions | rooms cleared | routes | turns | **seen** |
|---|---|---:|---:|---:|---:|---:|
| 1 | atrium | 2 | 0/20 | 6 | 13 | **12.9%** |
| 2 | north wing | 4 | 1/20 | 7 | 19 | 12.7% |
| 3 | reception | 3 | 0/20 | 14 | 15 | 9.8% |
| 4 | east wards | 5 | 1/20 | 1 | 56 | 7.3% |
| 5 | south hall | 4 | 1/20 | 12 | 21 | 5.8% |

Every tape is playable, every coverage figure was recomputed offline from its own
rosbag and agrees with the live one, and the supervisor behaved exactly as
designed throughout: it scanned where it stood, chose a door, timed out, nudged,
gave up, deferred and moved on.

**And not one `enter_room` completed. In any run. From any start.** Three rooms
were cleared, all of them scanned from a doorway or from the pose the aircraft
started in. Doubling the budget to 150 s, allowing five attempts and firing up to
eight back-off nudges changed nothing.

So the supervisor did what it was built to do -- it removed the failure that
capped the unsupervised runs (System 2 declaring victory at ~10%) and replaced it
with a single, named, counted one. That is progress of a kind, and it is not yet
more coverage.

### Why the doorway is impassable, from the logs

Measured across the 211 System-2 decisions in these five flights:

* **It is not the depth brake.** It never once commanded zero forward speed in
  any of the five flights. In the worst run it was never consulted at all.
* **It is the branch.** During an `enter_room` the model answers with an arrow --
  a turn, a look-down, a `STOP` -- rather than pixel coordinates, and only the
  coordinate branch runs System 1 and produces a flyable curve. No coordinates,
  no motion, whatever the door is like.
* **And the budget cannot contain a search.** At 15 deg per discrete turn and
  ~7.2 s per decision the aircraft yaws at about **2.1 deg/s**, so sweeping a
  full circle costs ~172 s -- longer than the whole mission. An `enter_room`
  issued when its doorway is not *already in frame* is arithmetically unwinnable
  before it starts.
* When the coordinate branch does fire, its modal answer is the floor ~2.5 m
  straight ahead, not the doorway. Raising the coordinate rate alone would not
  have entered the rooms.

Two of those are defects in this layer rather than in the policy, and both are
now fixed:

* **The order renamed its own target.** The direction word is derived from live
  yaw and the instruction is republished whenever its text changes, so a model
  answering a 15 degree turn every seven seconds had "on your right" become
  "ahead of you" become "on your left" faster than it could act on any of them --
  a feedback loop between the model's turns and the words it was given. The
  bearing is now **latched** when the mission is issued and re-derived at most
  every `bearing_hold_s`.
* **`"behind you"` is not a referent.** It names something the camera cannot
  see, and this policy answers that with `STOP` or an arbitrary turn -- never a
  turn-around, never coordinates. Out-of-frame targets are now asked for as an
  explicit turn first (*"turn to your right until you can see an open doorway,
  then go through it"*), and the mission generator **prefers a door already in
  frame**: a nearer one over the aircraft's shoulder now loses to a further one
  it can see, because at 2.1 deg/s bringing it into view costs more than the
  whole mission.

Neither had fired in the five runs above -- they are why some of those missions
were unwinnable. The next campaign is the one that tests them.

## Comparing the runs of a campaign

```bash
.venv/bin/python -m sparx_agency.tasks.planning.sjtu_internvla_n1.scripts.campaign_report \
    ~/sjtu_n1_recordings/<campaign> --target 1.22 -5.61
```

One row per run: verdict, routes committed, **what share of them were curves**,
metres of route, ground actually covered, net displacement, rotations, escapes,
hard blocks, the measured System-2 rate, **the share of the hospital it saw**,
and the closest the aircraft got to a world point the instruction names.

Under an exploration order `seen%` is the column that matters and the others are
diagnosis. It prefers each run's `N1 COVERAGE FINAL` line — written when the
video is closed, so it covers the whole flight — and falls back to the last
periodic one for a run whose recorder was killed outright. The campaign summary
gives the min/median/max across runs and **deliberately does not union them**:
each run restarts the world and re-ferries the aircraft, so they are five
independent samples of the same question, and adding their masks together would
describe a flight nobody flew.

Everything comes out of each run's `nodes.log` — no rosbag decoding, no ROS, no
model — so it runs in the plain `.venv` and on a campaign copied off the machine
that flew it. The positions are the aircraft's pose *at each decision*, so the
distance columns are a lower bound on the real track, which is the right way
round for judging whether a run went anywhere.

`config/hospital_areas.yaml` records, per area, the ground truth to judge
against: for `office_door`, that the bay has exactly one opening, at
(2.70, −0.20), and that the shortest flyable route from the start to the table
is 13.3 m.

### Which rooms it actually got into

`--regions` adds, under each run, the sequence of rooms and corridor stretches
its decisions happened in, and `--enter "<name>"` adds a column with the
decision it first reached a named one on:

```bash
.venv/bin/python -m sparx_agency.tasks.planning.sjtu_internvla_n1.scripts.campaign_report \
    ~/sjtu_n1_recordings/<campaign> --regions --enter "south-west room (2)"
```

This is the only column that answers a medium-horizon order, which names a room
rather than a point: "go into the one with the refrigerator" is scored by *which
region* the aircraft ended up in, not by how far it flew. It reuses
`core/planning/exploration/region_map.py` — the same ground-truth labels the
supervisor navigates by — and imports it lazily, so a campaign copied off this
machine still reports everything else without the repo on the path.

Run against the room-and-table campaign it immediately says something the
metres never did: three of those five runs left the reception heading *west*
and ended inside **the north-west room (3)** — through a 0.90 m door, into a
9 m² side room — while two reached **the central room (2)** the order named.

## Configuration

One file: `robots/SJTU/config/vla/internvla_n1.yaml`. The knobs that matter:

* `server.host` / `server.port` — where the N1 model server is.
* `camera.*` — the SJTU front pinhole (600×600, fx=fy=390.64). Passed to the
  server so it projects its pixel goal correctly; a wrong intrinsic is this
  platform's most expensive bug.
* `commit.*` — how much of each prediction to fly before re-inferring (NavDP's
  plan-commitment discipline). Kept short for the 0.25 m action-fallback steps.
* `follower.cruise_speed` / `follower.target_altitude_m` / `follower.max_*` — the
  pursuit speed, the altitude held after takeoff, and the SJTU airframe clamps
  (well under its 2 m/s ceiling).

## Topics

| topic | type | dir | note |
|---|---|---|---|
| `/simple_drone/front/image_raw` | `sensor_msgs/Image` | in | RGB 600×600 |
| `/simple_drone/front_depth/depth/image_raw` | `sensor_msgs/Image` | in | 32FC1 metres |
| `/simple_drone/odom` | `nav_msgs/Odometry` | in | pose + body twist (the feedback source) |
| `/simple_drone/navigation/instruction` | `std_msgs/String` | in | the language goal |
| `/simple_drone/state` | `std_msgs/Int8` | in | 0 landed, 1 flying — the follower will not command a landed aircraft |
| `/simple_drone/n1/trajectory` | `nav_msgs/Path` | out | the committed route (world), what the follower flies |
| `/simple_drone/n1/trajectory_full` | `nav_msgs/Path` | out | the whole prediction, for RViz |
| `/simple_drone/n1/info` | `std_msgs/String` | out | JSON: action, S1/S2 FPS, the S2 pixel goal, the live **phase** — what the recorder overlays. Republished several times a second, not once per decision, because a decision now lasts seconds |
| `/simple_drone/n1/altitude_offset` | `std_msgs/Float32` | policy → follower | metres off cruise, for the look-down dip |
| `/simple_drone/n1/hold` | `std_msgs/Bool` | policy → follower | stop translating and yawing; the model is thinking. Altitude hold stays live |
| `/simple_drone/n1/yaw_goal` | `std_msgs/Float32` | policy → follower | absolute world heading to rotate to — how a discrete TURN is flown |
| `/simple_drone/n1/blocked` | `std_msgs/Bool` | follower → policy | the depth reflex allows no forward speed at all. Latched, edge-triggered |
| `/simple_drone/cmd_vel` | `geometry_msgs/Twist` | out | body FLU — the drone's only control input |

## Reading a run back

Every run writes a rosbag beside its MP4, and it is a real bag: `metadata.yaml`
and a finalised mcap footer, so `ros2 bag info` opens it and any reader can seek
it.

That took a fix worth knowing about, because the failure is invisible and
total. rosbag2 finalises on **SIGINT** -- flushing its cache, closing the mcap
footer and writing `metadata.yaml` -- but a **non-interactive shell starts every
background job with SIGINT set to IGNORE** (POSIX: it is what stops a Ctrl-C in
a script from killing its own children). So `ros2 bag record ... &` inside a
script cannot be stopped with `kill -INT` at all; the teardown waits out its
grace and SIGKILLs it, and what lands on disk is a bag with a truncated final
record and no metadata. `ros2 bag info` refuses it outright. Measured before the
fix: four of five runs in a campaign unreadable, and the fifth only partly.

The fix is to un-ignore the signal in a subshell before exec'ing:

```bash
( trap - INT; exec ros2 bag record -o "${BAG_DIR}" "${BAG_TOPICS[@]}" ) &
```

The same reset is applied to the node launch. SIGTERM also finalises the bag and
would have worked; SIGINT is what rosbag2 documents, so that is what is sent.

## Tests

ROS-free, in the plain `.venv`:

```bash
pytest sparx_agency/core/planning/vlas/internvla_n1 \
       sparx_agency/tasks/planning/sjtu_internvla_n1
```

plus the shared pieces the flight now leans on:

```bash
pytest sparx_agency/core/planning/vlas/common/tests/test_turn_in_place.py \
       sparx_agency/core/planning/safety/tests/test_freer_side.py
```

The policy translation, the trajectory shaping, the stop-and-turn manoeuvre and
the path→trajectory timing are all unit-tested without ROS or Gazebo; the ROS2
nodes are thin wiring over them.

**The wiring itself is covered by `scripts/dry_run.py`**, which is where a unit
test cannot reach: it runs the real nodes against a fake drone and a scripted
server and asserts the four behaviours that matter in the air (see above). Run
it before spending a hospital flight — it has already found a knob the node
never read and an escape that could not escape.

## Middleware

The sim is Humble in a container; the host is Jazzy. `run_sjtu_n1.sh` picks the
RMW **from what is installed** — CycloneDDS when
`ros-<distro>-rmw-cyclonedds-cpp` is present, Fast DDS otherwise — and brings the
world up on the same one. Asking for an RMW that is absent aborts rclpy with a
dlopen error three screens into a redirected log, so it is chosen rather than
assumed.

Either way **shared memory has to be off**. Humble's Fast DDS and Jazzy's agree
that the shared segment is available (the container runs `--ipc=host` with
`/dev/shm` bound) and then fail to decode each other's samples: discovery
succeeds over multicast, so `ros2 topic list` is full, and every sample is
dropped, so `ros2 topic echo` hangs forever. It is indistinguishable from a
simulator that never started. The two profiles that fix it are
`robots/SJTU/setup/fastdds_udp_only.xml` and `cyclonedds_no_shm.xml`; the run
script exports whichever applies. Working by hand, export it yourself:

```bash
export FASTRTPS_DEFAULT_PROFILES_FILE=$PWD/sparx_agency/robots/SJTU/setup/fastdds_udp_only.xml
export FASTDDS_DEFAULT_PROFILES_FILE=$FASTRTPS_DEFAULT_PROFILES_FILE
```

## Known limitations

* **The upstream patches must be applied and the server restarted.** There are
  more of them than there used to be, and two are the difference between a
  server that answers and one that lies — see
  `tasks/planning/vlas/internvla_n1/upstream/README.md`. Without the trajectory
  patch the policy falls back to the coarse discrete action; without the
  quantiser patch System 1 returns HTTP 500 on every step that matters while the
  server stays "healthy".
* **Never run two followers.** Both publish `/simple_drone/cmd_vel`, the drone's
  only control input, and the result is not a bad flight but a meaningless one.
  `run_sjtu_n1.sh` now launches its nodes in their own process group, signals the
  group, and sweeps for strays at both ends — because a teardown that only
  signalled `ros2 launch` was orphaning every node it started, and five runs of
  orphans is what capsized the aircraft nobody could explain.
  `scripts/goto_area.py` publishes `cmd_vel` too: it is for use *between*
  recordings, never during one.
* **Takeoff is confirmed, not commanded.** The plugin silently drops
  `/simple_drone/takeoff` from the wrong state, and a whole recording has been
  lost to an aircraft sitting on the floor at state 0 while the policy committed
  routes to it. `scripts/ensure_flying.py` retries until `/simple_drone/state`
  says 1, and refuses outright if the aircraft is capsized.
* **There is no landing sequence during flight.** The teardown stops the
  aircraft, then lands it; interrupt it any other way and the plugin holds the
  last twist for ever.
* **The obstacle reflex is a brake, not a planner.** It caps forward speed on raw
  depth; it does not route around anything. Keep `cruise_speed` conservative --
  eighteen of the hospital's twenty-six doorways are 0.93 m clear against a
  0.63 m airframe. The blocked-forward escape (back off, look elsewhere) is a
  *reflex* on top of it, not a route: it breaks a deadlock and hands the
  decision straight back to the policy, which may well walk into the same wall
  again. Nothing in this stack remembers where an obstacle was.
* **The reverse in that escape is unguarded.** This airframe has no rear sensor.
  It is bounded at `follower.escape.back_s × back_speed` and justified only by
  retracing ground the aircraft was occupying seconds earlier. Do not raise it
  to something that would reach ground the aircraft has not been on.
* **Model settings only apply to the `/agent/init` that creates the agent.**
  Changing an intrinsic, `sys2_max_forward_step` or `sys1_continuous_only`
  against a running server does nothing at all; the client warns, but the fix is
  to restart the server.
* **Holding still to think makes a deadlock deterministic.** It is worth it --
  the observation, the decision and the anchor become one place -- but a blocked
  aircraft now asks from a byte-identical frame and gets a byte-identical
  answer. The escape above exists because of this, not in spite of it.
* **The coverage percentage is geometry, not comprehension.** It says the camera
  had a clear line, in plan view, to that share of the building's floor. It does
  not say the model looked at the frame, understood the room, or would recognise
  it again — nothing in the measurement reads a pixel. Treat a rising curve as
  evidence the aircraft went somewhere new, and the overview panel's unwashed
  rooms as the list of what it never reached. See "How much of the hospital did
  it see".
* **The instruction has no completion condition, and that is not a bug that the
  measurement fixes.** A run under the exploration order ends when the clock
  does. `N1 STOP` from System 2 is still honoured, and in the hospital it has
  never once been emitted.

