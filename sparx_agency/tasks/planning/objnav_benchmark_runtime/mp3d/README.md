# MP3D ObjectNav — execution guide

For native ASCENT versus legacy closing on the same starts, see [the offline-first paired study](ASCENT_PAIR.md), including the exact 698 historical losses and separate regression controls.

## Visual multi-floor RPT

`--preset ascent-multifloor-shadow` and `--preset ascent-multifloor` are explicit MP3D v1 comparisons;
the original `ascent` control is still the default. The shell launcher and `mp3d.run` also recognize the
exact [preset paths](../presets/README.md#visual-multi-floor-comparisons-mp3d-v1-only). Provision the
[trusted RedNet receipt](../../../mapping/scene_graph/serve/README.md#rednet-for-visual-floor-comparisons)
separately. `--rednet-url` defaults to `http://127.0.0.1:18117`, `--rednet-timeout-s` to 30, and
`--rednet-receipt` to `$MODELS/native-vision/rednet_semmap_mp3d_40.source.json`. Only statistical arms
take `--ascent-priors-dir` (default `$MODELS/native-vision/ascent/statistic_priors`).
`MODELS` defaults to `~/models/objnav`. No live evaluation is implied: **preflight can start services
and fetch data**. For authorized comparisons use new roots, identical selections and seeds,
`--full-records --record-log-only`, and the same frozen source, perception, closing, VLM and renderer.

For **Habitat-sim 0.3.1**, explicitly select the `ascent_nav` interpreter via `HAB_PY` and
check `configuration.runtime["habitat-sim"]` in preflight and `config.runtime` in each shard.
The protocol's 0.2.4 reference is historical, not a runtime selector. In `agent` mode the bridge
requests an agent-sized mesh via `SimulatorConfiguration.navmesh_settings` on 0.3.1.
Keep start validation enabled and check the actual 0.18 m radius and 0.88 m height in
`navmesh_by_scene`. Never accept a geodesic mismatch or exclude starts to get a full score.
The GT/YOLO map utility uses `hm3d.episode_levels.survey_levels` offline only; these labels
are not available to either live service arm.

`MP3D_REQUIRED_SIM=0.3.1` rejects a different package or module version before scene loading.
On the 4090 workstation, start from a frozen source copy with both presets, the licensed split
under `~/datasets` (scenes under `mp3d/scene_datasets`), local Qwen3-VL 8B Instruct, native
ASCENT/MobileSAM and the RedNet receipt. Use an absolute, dedicated campaign `ROOT` outside the copy:

```bash
systemd-run --user --collect --unit=mp3d-visual-031 --working-directory="$PWD" \
  -p KillMode=mixed -p TimeoutStopSec=180 -p Restart=on-failure -p RestartSec=90 \
  "$HOME/miniconda3/envs/ascent_nav/bin/python" -u -m \
  sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.supervise_visual "$ROOT"
```

The supervisor uses private loopback ports 11563, 18413, 18416 and 18117. It sizes the pool
after concurrent image requests, pins the service configuration, and replays the original GPU
plan on restart. Reuse the same root and source to resume at the last finished episode, not
mid-action. `F/` is the primary run; `--preset ascent` runs the control in `A/` only after
the first service releases the root lock. Check `support/F/status.json` for `validated` and
`support/F/report.json` for results. A completed aggregate alone is not validation.

To analyze **completed** journals offline from the repository root:

```bash
python -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.multifloor_report \
  A=runs/mf_v1_A F=runs/mf_v1_F --storey-m 0.5 --resamples 10000
```

The first arm is the reference. Incomplete, duplicate or unmatched selections and incompatible identities
are errors; agent errors remain in the denominator. `--json` and `--markdown` write the analysis.
The report uses paired bootstrap differences (seed 17) and exact McNemar. `--levels-csv none` omits
supplementary survey labels. Optional `--stair-annotations` is an independent JSON object keyed by episode
ID with lists of `{floor_id, direction, entry, visible}`: the source discovery ID, sign (+1 or -1), entry
XY in metres and a visibility Boolean. Missing labels and empty denominators are unavailable, not zero.
Never feed those labels to the policy. A shadow recommendation is not an executed change of storey.

## Micro-frontier pruning on the laptop

From the repo root run `bash sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/run_micro_frontier_ab.sh`.
This is **GT vs GT**, not the one-house detector comparison below. One snapshot of the working
Python tree, including uncommitted code, runs both visual `rpt` arms. The only policy change is
`frontier_lifecycle.micro_frontier_pruning` (OFF vs ON). The seed-17 shuffle of the MP3D v1
validation split chooses 50 starts without replacement, then groups them by scene. Both arms
use the same ordered IDs, published poses and targets, GT visible-instance boxes and masks,
500-action budget and official scoring. Scene pairs run sequentially, alternating the first arm.

Needs the installed MP3D assets under `~/datasets`, `HABITAT_ENV` (default `~/miniconda3/envs/habitat`),
the local `nvidia/cuda:12.8.0-base-ubuntu24.04` image for **CPU-only** Mesa rendering and the
`qwen2.5vl:3b` model in `PAIR_OLLAMA_FROM`'s named volume (default `ollama-scene-graph-gpu-np2`).
Only the private one-slot VLM uses the GPU. The shared service is not restarted; there is no
detector server, SAM, answer replay or download. `gpu.csv` samples total card usage every 2 s.

Output: `runs/mp3d_micro_frontier_ab50/` or the first positional argument. Repeat the command
to resume the frozen experiment; use a new output directory to test new code. Follow `study.log`.
`comparison.md`, `comparison.json` and `episodes.csv` require all 50 pairs, matching actual
reset poses, identical non-treatment settings, live VLM traffic and active probe counters.
To regenerate those files without inference, run the `mp3d.micro_frontier_ab` module under
`sparx_agency.tasks.planning.objnav_benchmark_runtime` with `RUN_DIR --report-only`.
The signed differences are ON minus OFF. This is a GT diagnostic subset, not a full-split score.

## Paired GT vs YOLO-World on one house

From the repository root: `./scripts/run_gt_yolo_scene.sh --scene-id 2azQ1b91cZZ`. `SCENE_ID` is also an environment variable. The default is **50 reachable MP3D v1 validation episodes in this house**, uniformly sampled without replacement with seed 17, all GT first, then the same ordered IDs with YOLO. Both use the base `rpt` policy, the same live frontier VLM (default `qwen2.5vl:3b`), box depth and **no segmentation**. The GT detector still uses its normal on-object filter. This isolates detector effects; it is not a comparison of GT masks against YOLO boxes.

**Office handoff:** the default 50 IDs are checked into [sets/gt_yolo_val50.json](sets/gt_yolo_val50.json). Use `./scripts/run_gt_yolo_scene.sh --scene-id 2azQ1b91cZZ --prepare-only` to verify reachability and the digest of their ordered IDs, published starts, orientations and target categories **without running any episodes**. No ID is replaced if the office data differs. Other scenes, counts or seeds still get a reproducible local sample. When ready, remove only `--prepare-only`. If the office server uses the 7B model, add `--model qwen2.5vl:7b` to **both** invocations. Use this entry point, not `run_4090.sh --run`, which launches a whole-split campaign. An actual paired run checks the local detector interpreter, checkpoint and plotting import before starting GT.

Prerequisites: the licensed scene and annotations, the MP3D episodes and registered semantic scene config, the Habitat interpreter with the runtime requirements (including Matplotlib), a working YOLO detector environment/weights, and the VLM service. See the installation and service instructions below. The launcher honors `HAB_PY`, `DETECT_PY`, `DATA`, `MODELS`, `YOLO_WEIGHTS`, and `OLLAMA_MODE` (e.g. `external` for an existing Ollama). On a small GPU shared with an already-running VLM, `GPU_PLAN=off HABITAT_RENDER=software` runs YOLO and the renderer on CPU. Use the same rendering settings for both arms. No `--standard-inputs`, answer replay, or model stub is used.

On this laptop, if `ollama-scene-graph-gpu-np2` is installed and no endpoint or Ollama mode was specified, the script runs an isolated single-slot CPU Ollama using the already-installed image and a read-only mount of its model volume. It disables the problematic multimodal prompt cache, binds only to `127.0.0.1:11488`, defaults to software rendering and removes its own container on exit. It never stops the shared server. Set `PAIR_OLLAMA_FROM` / `PAIR_OLLAMA_PORT` to select another model-volume container / port, or explicitly set `LLM_BASE_URL` and `OLLAMA_MODE=external` to use a healthy dedicated GPU endpoint for faster runs. Keep that endpoint fixed on resume. Prepare-only and analyze-only never start an Ollama container.

- `--prepare-only` checks the house, generates the common navigable grid and freezes `manifest.json` (IDs, published start XYZ/quaternion, goal category, dataset/annotation hashes); no benchmark runs. `--episodes 1` makes a separate quick smoke. `--help` lists overrides.
- Default results: `runs/gt_yolo_<SCENE_ID>_<seed>_<count>/`. Repeat the same command to resume an interrupted arm. `--analyze-only` with the original arguments regenerates the report after both arms finish; it needs Habitat and the scene but **no detector or VLM service**. Changed inputs, missing/duplicate rows, different actual reset poses, agent errors, incomplete traces or incompatible policies prevent publication. Use a new `--output` for a different study.
- `analysis/report.md`, `summary.json`, `episodes.csv`, `paired_deltas.csv`, and `by_category.csv` contain the results. PNGs compare trajectory entry density and revisits on the same navmesh floor plan for each physical storey, with a signed YOLO-minus-GT panel, plus common-bin histograms of steps, coverage and revisits. Keep the per-arm log-only recordings for re-analysis; long runs can occupy many GB.
- Coverage is **observed**, not just physically visited: the fraction of the whole house’s navigable grid centres ever observed free by the first **matched** target detection, or the last decision if none. Occupancy journals are registered in world ENU; overlapping storeys are separate, with slopes assigned to the nearest storey. The denominator includes every island and floor, not just where that episode could walk. Grid size defaults to 0.25 m. A revisit is a return to a previously entered `(storey, x-cell, y-cell)` after leaving; standing, turning and looking do not create revisits. Heatmaps sum counts *after* computing each episode separately.
- A separate evaluator replays only the recorded actions, checking each pose/pitch against the log. It judges accepted target-class boxes against visible **published target instances** (oracle resolution and on-object filter, box IoU ≥ 0.5). First report vs first matched detection, geodesic distance to a goal viewpoint vs measured camera-to-instance range, and false lock vs false STOP are distinct columns. A false lock is a confirmed target lock whose evidence box does not match a goal instance on its sighting frame. Failed episodes with visible goals but no true detection are misses; timeouts with no visible goal are reported separately. Missing distances are blank, not zero. Oracle frames, goal coordinates and floor plans are never fed to the YOLO policy.

The Matterport3D adapter of the shared ObjectNav search. **One algorithm, three
simulators**: the search policy, the perception services, the action converter,
the recorder and the scorer are the same code that runs on Gibson and HM3D; this
package is the *MP3D simulation driver* and nothing else. Everything that is
specific to the simulation lives here and only here:

| What | Where |
| --- | --- |
| Step size (0.25 m), turn (30°), tilt (30°), the six actions, the pitch the method keeps to | `protocol.py` → `MP3DProtocol.actions()` |
| Camera: 640×480, HFOV 79°, mounted at 0.88 m, depth 0.5–5.0 m, the depth-hole fill rule | `protocol.py` → `camera()`, `depth_holes()` |
| Body: 0.18 m radius, 0.88 m height; sliding off; the navmesh the run is scored on | `protocol.py` → `MP3DEnv.__init__` hands them to the shared Habitat bridge |
| Scoring: explicit STOP **strictly under 0.1 m geodesic from a published goal viewpoint** | `../habitat/env.py` → `HabitatObjNavEnv.measure()`, `../habitat/geodesic.py` |
| Step budget 500; `l`, `d0`, `dT`, `p`, SR, SPL, SoftSPL as habitat-lab computes them | `env.py`, with the distance from `../habitat/geodesic.py` (habitat-lab's measure, shared) |
| The published episodes, goals and scene files; the 21-category vocabulary | `dataset.py`; `core/planning/objnav/labels/datasets/mp3d.py` |
| Kinematic self-check bounds for habitat-sim's recomputed navmesh | `protocol.py` → `kinematics()` |

**Scoring distance is not stopping range.** The scorer asks for the shortest
walk on the agent's navmesh from the STOP to *any* published viewpoint of
*any* goal instance. Neither horizontal proximity across a wall or storey,
nor 3-D Euclidean distance to the object's mesh or centre is the test. The
viewpoint's heading and object visibility at STOP are not tested again.

The policy gets no viewpoint coordinates or distance-to-goal. Its default
0.9 m criterion is a proxy for where MP3D's viewpoints lie: the hypotenuse
of the measured near-edge range in the plane and the estimated height of the
object's underside above the floor. After confirmation it advances in 0.25 m
strides against that estimate. By default a refused stride ends the approach;
so does a stride predicted to leave less than 0.30 m to the **memory in the
plane**, or less than the body radius to a measured near edge. A wall
picture can trip the 0.30 m guard while the 3-D reading still exceeds 1 m.

For the recovery-oriented RPT setting, pass
[sets/policy_final_approach_recovery.json](sets/policy_final_approach_recovery.json)
to `--policy-config`. It sets the estimated stop range to 0.4 m and allows
one oblique stride across observed, body-clear floor. In the
[57-episode paired study](results/mp3d_final_approach_3b_20261129/summary.md)
it recovered 14 near misses without losing a successful control, but increased
simulator contacts and reduced control SPL. Checking the straight stride
against the observed floor also failed to prevent extra contacts on individual
controls. The recovery profile is opt-in; the reference policy and scorer
are unchanged.

## One command (the launcher)

For **2,195 MP3D v1 val episodes on a 24 GiB RTX 4090 / 64 GiB PC**, use
[`run_4090.sh`](run_4090.sh). It previews by default; see the [workstation run instructions](../README.md#full-hm3d-and-mp3d-validation-on-one-rtx-4090).

```bash
cd ~/GIT/TheAgency
sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/run_benchmark.sh            # the full published val split
sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/run_benchmark.sh --jobs max  # ... as many scenes at once as the card holds
```

`run_benchmark.sh` is the whole benchmark at the push of a button:

1. **Data.** Checks the installation (`assets.py --check`): the 2,195 episodes
   in 11 scenes with 21 categories, and every scene's `.glb` and `.navmesh`.
   The public episode archive is **fetched automatically** when absent (173 MB,
   no credentials). The scenes are licensed and must already be installed
   (section 1.2); the launcher names exactly what is missing.
2. **Services.** The GPU plan, Ollama with the two LLM roles, the YOLO-World
   detector started with the MP3D table's vocabulary on port 18093, the
   optional segmenter, FFmpeg for recordings — `../benchmark_services.sh`,
   shared with Gibson and HM3D.
3. **Preflight.** The frozen configuration without a mesh: protocol, runtime
   versions, method and services, dataset manifest (`<output>/preflight.json`).
4. **The campaign.** One `mp3d.run` process per scene (`campaign.py`), each
   validating its starts on the navmesh it scores on (`VALIDATE_STARTS=1`:
   every start's `l` must reproduce the publisher's own `info.geodesic_distance`
   to 1 mm, or the scene refuses to run), then the aggregate
   `campaign_summary.json` with `complete: true` only when all 2,195 episodes
   of all 11 scenes finished.
5. **Reports.** Per scene `comparison.md` (our row under SG-Nav's and ApexNav's
   transcribed rows, at the official 0.1 m radius *and* re-scored at ApexNav's
   0.2 m) and `audit.json`.

`--output runs/X` resumes an interrupted campaign (finished scenes kept,
started scenes continued). `--status runs/X` prints the live progress. Run
`run_benchmark.sh --help` for every option (`--scene`, `--limit`, `--smoke`,
`--record`, `--category`, `--episode-ids-file`, `--agent falcon-yolo`, ...).

### Reproduce the 7B policy with three other frontier VLMs (4090 workstation)

[Completed four-model comparison](results/mp3d_v1_val_gt_vlm_sequence/comparison.md) — 2,195 episodes per model, with success counts, SPL and distance to goal.

From this directory: `./run_vlm_sequence.sh --detach` starts **or resumes** Qwen3-VL 8B → Gemma 4 12B QAT → Gemma 4 26B-A4B QAT. Each runs the full 2,195-episode v1 validation split, `rpt`, seed 17, GT only, with the same detailed, video-free records as [the 7B reference](results/mp3d_v1_val_4090/analysis.md). No answer replay. The historical policy is checked out privately under the run root (`5781b697`, before the stair and bearing changes); only the image-request transport/metadata from `7b068f51` is overlaid. The preflight compares the frozen method with the reference before starting a worker.

- **Isolation:** a transient systemd **user service** runs independently of the editor. It starts `~/models/objnav/runtimes/ollama-0.40.18/bin/ollama serve` with `~/models/objnav/ollama` on dedicated loopback port **11461**. An occupied port is refused, not reused. The dataset's `run_benchmark.sh` receives the explicit `LLM_MODEL`; it cannot pull another model or start a detector. All arms use 4,096 context / 32 output tokens, batch 256; both Gemmas send `think: false` on image requests.
- **Admission:** two request slots for 8B/12B, one for 26B. Concurrent three-view image probes verify GPU residency and measure memory before admitting workers. The ceiling respects the 88% VRAM gate, 1,400 MiB and 6 GiB host RAM per renderer/worker, display and host reserves, CPUs and request slots. The live governor can lower it. No model overlaps the next.
- **Monitor:** `./run_vlm_sequence.sh --status`. Default root: `runs/mp3d_v1_val_gt_vlm_sequence/` from the repo root. `orchestrator.log` and `status.json` track the sequence; `support/<stage>/` holds append-only service/launcher logs, the GPU probe and governor samples. Each numbered stage has its own `run.log`, shard journals, `utilization.csv` and `campaign_summary.json`. `answers/<stage>/` is separate from every other arm.
- **Recovery:** `--stop` stops only this service. After a host restart, deliberate stop or repaired failure, run `--detach` again with the **same root**. Completed stages are verified and skipped; partial shards resume from their episode journals with the recorded GPU plan. A transient launcher failure is retried up to twice; a persistent failure, changed identity, or scored agent error stops the sequence rather than advancing. Do not delete completed rows or bypass config checks to force a resume.
- **Compare:** `comparison.md` in the run root starts with the archived 7B row. A new row is added only after the summary is complete and the merged journals contain exactly the reference episode IDs and targets, with no duplicates or agent errors. These are **GT upper bounds**, not publishable benchmark results.

The three new arms share Ollama **0.40.18**. The archived `runs/mp3d_v1_val_4090/ollama.log` identifies the 7B server as **0.21.1**. The navigation policy and episode set are held fixed; the historical row is not a same-inference-runtime control.

## Paired visual-frontier lifecycle study

An ordinary `--agent rpt` run scores each anchored frontier ID once. To test re-scoring, pass
`--policy-config` with `frontier_lifecycle.mode` set to `three_view` for cumulative views, or `upgrade`
for better geometric evidence. Recording cluster diagnostics alone does not enable re-scoring.

[Completed study: five arms × 64 starts, metrics and episode pairs](results/mp3d_anchor_paired64_20261130/summary.md).
The opt-in [gain-.08](sets/policy_frontier_gain_008.json) and [routing floor .10](sets/policy_frontier_route_floor_010.json)
profiles each change just one setting from ordinary A+B; neither is an established improvement over the pristine baseline.

**Fair route-commitment comparison.** From the repo root, run
`bash sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/run_two_view_hard64.sh --route-commitment`.
This uses only the reference hard-64 IDs, seed and GPU admission; the old GT detector runs are **not**
controls. It runs `5f4ffa3d` and a frozen copy of the working policy on the same starts, both in `anchor`
mode with `--standard-inputs`. Serve the MP3D-scoped Grounding DINO detector on **CPU**, on loopback
port 18093 in the worker's `ollama-scene-graph-gpu-np2` network namespace (see standard inputs below).
No weights are downloaded. Detector admission precedes VLM inference; the renderer never gets the GPU.
The output defaults to `runs/mp3d_route_commitment_hard64_3b_gpu/`. A new comparison requires a new
output directory; a resume uses the frozen sources. `comparison.md` is written only after both arms
have all 64 distinct starts with matching configuration and no agent-error or fallback-only VLM episodes.

For the reference **Ideal (GT)** benchmark setting, use `--route-commitment --ideal-gt`. This is a separate
paired run (`runs/mp3d_route_commitment_hard64_3b_gpu_ideal_gt/`), not a resume of the service-detector
study. Both arms use the benchmark RGB-D and agent pose, the same visible-instance boxes and target masks,
and the same GPU VLM. Neither receives the pathfinder, hidden goal viewpoints or ground-truth floor geometry.
Navmesh start validation and success/SPL scoring stay on the evaluator side.
See the [as-run comparison and episode pairs](results/mp3d_route_commitment_hard64_3b_gpu_ideal_gt/comparison_as_run.md):
the full 64-start result includes one candidate agent error scored as a failure.

The passive observer returns the original command unchanged.
It counts a mid-route solve when RPT* runs again on an unfinished frontier leg, excluding arrival,
retirement, floor change, observed obstruction/refused motion, and takeover. A no-target step is a
nonterminal search command with neither a frontier ID nor waypoints, outside the initial scan and
target closing. Both are counts, not percentages of steps. VLM calls are attempts, and SR, SPL and
steps are averaged per episode. No world-frame action recording or answer replay is required.

**Soft commitment (RTX 4090, Qwen3-VL 8B).** From the repository root, use the Habitat interpreter:

```bash
~/miniconda3/envs/objnav-habitat/bin/python -u -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.soft_commitment_hard64
```

This is a new, three-arm closed-loop trial. Both historical policies (`5f4ffa3d`, `f8535f2b`) are
executed again, not imported from the 3B table. It freezes the tested working Python sources, fixes
the ordered IDs and targets against the published pairs, uses exact visible-instance boxes/masks and
seed 17, and shares one private `qwen3-vl:8b-instruct` server across concurrent scene-local shards.
Worker admission uses concurrent image probes and the workstation's RAM/VRAM headroom. It neither
downloads weights nor uses answer replay. Repeat the command to resume the same frozen experiment;
use `--root` with a **new empty directory** to evaluate a different policy. Under
`runs/mp3d_soft_commitment_hard64_qwen3vl8b_ideal_gt/`, `experiment.json` pins the inputs and
`admission.json` records actual GPU admission. The per-shard `progress.json` and `episodes.jsonl`
survive interruption. `--report` publishes `episodes.csv` and `comparison.md` only for complete,
matched arms, keeping failed STOPs, timeouts, and agent exceptions separate.
[Completed 8B comparison](results/mp3d_soft_commitment_hard64_qwen3vl8b_ideal_gt/comparison.md) and
[episode triples](results/mp3d_soft_commitment_hard64_qwen3vl8b_ideal_gt/episodes.csv): baseline 24/64,
rigid 26/64, soft 22/64. Rigid also had the highest mean SPL; the softened behavior is not a measured improvement.

**Disjoint replication (hard-128).** The `mp3d.soft_commitment_replication` module, in the same
package and Habitat environment, freezes a second 64 (or resumes it); `--prepare-only` stops before
inference. It keeps eight starts per original scene and excludes the first 64 and older tuning IDs.
The hard-400 cap leaves too few in one scene, so selection reuses the underlying hashed historical
validation survey and its agent-navmesh/branching/hardness gates rather than relaxing a threshold.
The softened source is pinned at `87e3cf06` and must match the first run's actual Python fingerprint.
After completion, `mp3d.soft_commitment_replication_report` checks like-for-like per-shard configs
across both cohorts and emits `combined/{comparison.md,episodes.csv,statistics.json}` in the second
run root. It never schedules a rollout. All three pairwise SR and SPL contrasts share a six-test Holm family.
[New 64 and combined 128 tables with paired tests](results/mp3d_soft_commitment_hard128_qwen3vl8b_ideal_gt/comparison.md):
soft leads on the extension alone, but no pooled SR or SPL contrast is significant. The archive includes the
[independent selection](results/mp3d_soft_commitment_hard128_qwen3vl8b_ideal_gt/new64/selection.csv) and
[all episode triples](results/mp3d_soft_commitment_hard128_qwen3vl8b_ideal_gt/episodes.csv).

**Disjoint easy-128.** In the same Habitat environment, run `mp3d.soft_commitment_easy128` (or
`--prepare-only` to freeze without inference) and then `mp3d.soft_commitment_easy128_report` to verify
the worker controls and calculate the easy-only paired tests. The default root is
`runs/mp3d_soft_commitment_easy128_qwen3vl8b_ideal_gt/`; workers, their journals and the private server
log are separate from all hard runs. The 16 shortest eligible same-storey starts per house are ranked
by agent-navmesh distance to a published goal viewpoint, not by whether any policy succeeded. Ties use
episode ID. Exclude all hard-128 IDs and any native spawn within 1 cm of a hard or previously selected
easy spawn in the same scene. Only the evaluator sees this geometry. The success radius stays 0.10 m.
As on hard-128, the three pairwise SR and SPL contrasts share a Holm family. When primary results are
statistically unresolved, prefer the contender minimizing both VLM calls and mid-route replans.
[Completed easy-128 report](results/mp3d_soft_commitment_easy128_qwen3vl8b_ideal_gt/comparison.md) ·
[episode triples](results/mp3d_soft_commitment_easy128_qwen3vl8b_ideal_gt/episodes.csv) ·
[overlap audit](results/mp3d_soft_commitment_easy128_qwen3vl8b_ideal_gt/overlap.json). Rigid won the
efficiency tie-break; its numerical SR and SPL leads were not statistically significant.

From the repository root on the MP3D workstation, run `.venv/bin/python -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_paired runs/mp3d_anchor_paired64_final_20261130`.
It uses the scene survey, eight eligible scenes, eight distance strata per scene, seed 17, and minimum start distance 3 m.
The immutable reference is `3b3e315a` (not the older four-model study); `ids.json` and `experiment.json` freeze the
sample and candidate source hashes. A private Ollama 0.40.18 with the installed Qwen2.5-VL 7B, measured GPU admission,
GT perception, start validation, full 500-step budget and video-free decision recordings are identical across arms.
Re-running the command resumes incomplete scenes. Do not point it at someone else's Ollama or accept changed configs.

After all three arms complete, run `~/miniconda3/envs/objnav-habitat/bin/python -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_paired_report runs/mp3d_anchor_paired64_final_20261130`.
`paired_metrics.json` verifies the 64 IDs, targets, service identity and configuration before reporting official SR/SPL,
episode-paired within-scene bootstrap intervals, upgrades, attempted requests per 100 **all** actions, and the share of
**frontier-follow** actions whose commanded node location drifted more than 1.5 m from first scoring. Direction concordance
compares the VLM's probability ordering with candidate bearings projected onto the first horizontal segment of the true
shortest path to a published goal viewpoint, on visual-frontier actions with at least two scored unvisited nodes.
Equal probabilities earn half credit; equal directions are excluded. Each eligible decision weighs once. The evaluator
loads a renderer-free agent navmesh **after** the run; no privileged information enters the policy. This is a fixed,
distance/scene-balanced same-floor GT-perception subset, not a population-weighted or full-split result.

An explicitly named threshold experiment uses `frontier_paired ... --refinement NAME --policy-config FILE`. This creates
a separate arm, with the original snapshot, starts and score caps; comparing it on these episodes is exploratory tuning.

### Hard-64: cumulative three-view scoring vs gain-.08

With the Habitat interpreter, run `python -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_paired runs/mp3d_three_view_hard64_3b --three-view-hard64`.
This mode needs a **private** Ollama on loopback port 11461 serving `qwen2.5vl:3b`, the installed MP3D v1 val assets
under `~/datasets`, and the Mesa software renderer (no hardware EGL devices visible). No model is downloaded and no
answer cache or stand-in is used. It selects eight starts per scene from `sets/hard400_v1.csv`: at least one historical
failure or median SPL <= .35, ranked by failure votes, then the frozen difficulty score, then ID. It freezes the IDs and
source trees before scoring, pairs both policies within each scene, and resumes incomplete scenes. The control is the
actual prior anchored code (`26f19d1d`, gain .08); the candidate adds views up to three. Both use seed 17, identical
ground-truth target/stair perception and official STOP/SPL scoring. `comparison.md` is written only after all **64 pairs**
are verified; its companion `paired_metrics_gain008_three_view.csv` contains the episode pairs. This deliberately hard
sample is not a full-validation estimate.

To run inference on an explicitly selected local GPU Ollama, add `--gpu-ollama-port 11434` (for example
`ollama-scene-graph-gpu-np2`) and use a **new output directory** when switching from CPU. This requests full
offload, checks GPU residency after a three-panel image request and after each scene/arm, and records the
placement in `admission.json`. Only the VLM needs a GPU; Habitat still uses the software renderer.
On an Ollama build that returns empty HTTP-200 image answers with `Unexpected empty grammar stack` in the
runner log, isolate a study-only loopback endpoint with `LLAMA_ARG_CACHE_RAM=0` and one request slot. Verify
repeated image requests (not just one cold probe) before starting fresh. A scene containing an episode where
every VLM request failed is rejected, including on resume; isolated failures are counted in the report.

**Two-view cap arm (laptop).** Run `bash sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/run_two_view_hard64.sh`
from the repository root to start **or resume** `runs/mp3d_two_view_hard64_3b_gpu/`. It reads the completed
`runs/mp3d_three_view_hard64_3b_gpu_nocache/` study without executing either reference arm. Optional arguments
are the output and reference directories, respectively. The launcher checks the 64 IDs, pins the reference
results and model digest, and freezes one candidate checkout. A separate cache-disabled endpoint inside
`ollama-scene-graph-gpu-np2` must pass repeated image probes, full GPU offload and CUDA vision checks.
The Habitat container has no GPU. Before every scene, its entire effective configuration must match the measured
three-view worker except the view cap (2 instead of 3) and the frozen source fingerprint.

Each completed episode is flushed and fsynced to `two_view/<scene>/episodes.jsonl`. After interruption, the
same command validates and skips the committed prefix, backs up only a torn final write and retries the
unfinished episode. Follow `study.log` and the per-scene `progress.json`. Once all 64 new results exist,
`comparison.md`, `comparison.json` and `paired_episodes.csv` compare the three arms on exactly the same starts;
calls/100 actions is the ratio of total calls to total actions, not the mean of per-episode ratios.

**Single-episode frontier diagnostic.** With the benchmark stopped, run
`bash sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/run_two_view_hard64.sh --debug-frontier-episode 8194nk5LbLH/000042`.
This mode runs **one** hard-64 ID with the two-view policy and never schedules a benchmark arm. It uses the same
GPU admission and CPU-only Habitat renderer, then releases the GPU before exporting the visualization. Supply an
empty output directory as the next argument for subsequent runs; the default is `runs/debug_frontier_clusters/`.
Set `IMAGEIO_FFMPEG_EXE` to a working local FFmpeg with libx264 if the Habitat environment has no such encoder.

`--record-frontier-clusters` on `mp3d.run` saves the live cell indices, constituent part sizes/goals and birth steps
in the decision log alongside the existing anchor, goal and VLM score. Ordinary recordings are unchanged.
`frontier_cluster_video RECORDING --output OUT` (module under `objnav_benchmark_runtime`) needs only that recording:
it writes one north-up PNG per decision, one explicitly labeled terminal pose, H.264 `frontier_clusters.mp4`,
and lossless `cell_masks/` (uint16, grid row/column coordinates, value = ID + 1, zero = no frontier).
Anchor rings and goal crosses have separate leader labels, including `pending` scores and `NEW` only on the birth step.
`frame_index.jsonl` and `merge_steps.csv` retain per-part cell counts and observed unknown-facing directions;
several raw parts belonging to one active node does **not** mean multiple historical IDs were fused.
The decision overlay reads the solver's actual returned order and solve step, distinguishes a fresh solve from a
held/pruned order or fallback pick, and highlights **only** the ID in the issued frontier command. A cached ID is
not the motion target during warmup or object approach. A green diamond marks the commanded frontier; the green
line is its issued waypoint path. `planner_decisions.csv` and `vlm_scores.csv` separate decisions from model
responses (a score shown on ten frames is one answer, not ten). Use `--refresh` to regenerate the same recording's
media without re-running inference; the recorded trajectory and lossless ID masks are not recomputed from a planner.

On the machine holding the hard-400 **raw journals**, the offline `frontier_score_distribution` module
(under `sparx_agency.tasks.planning.objnav_benchmark_runtime`) accepts an arm directory such as
`runs/mp3d_hard400_gain008_20261130/arms/gemma4_12b-it-qat/gain008` and `--model gemma4:12b-it-qat`.
It prints exact response counts, the percentage at 0.05 and quantiles for the fixed 64 matched IDs by default;
use `--ids` for another explicit cohort. It needs no GPU. The portable `metrics.json` and `episodes.csv`
retain score ties and update magnitudes, **not** the individual probabilities necessary for a histogram.

## Ground-truth perception (the upper bound)

For the four-model, 400-start frontier study, see [Hard-400 protocol and operations](HARD400.md). Its **active tuning profile** is [gain .08](sets/policy_frontier_gain_008.json); this does not change the generic policy defaults or the pristine baseline.

```bash
sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/run_benchmark.sh --perception ground-truth --jobs 6
```

As on HM3D: habitat-sim's semantic sensor answers the detector and segmenter
contracts (tight boxes, labels, exact instance masks, confidence 1.0; instances
under 64 px not reported), the method is otherwise unchanged, no detector or SAM
is started, and the run is **non-publishable**. Output defaults to
`runs/gt_oracle_mp3d_2195ep_<stamp>`.

**The semantic config is required.** The scenes' `_semantic.ply` and `.glb` are
in different frames; the publisher's `mp3d.scene_dataset_config.json` registers
one to the other, and habitat-sim's built-in `"default"` does not (measured
2026-11-04, habitat-sim 0.2.4: 8 of 418 rendered ids lay on their objects in
X7HyMhZNoso under `"default"`, 604 of 630 under the config). The launcher installs
it (`assets.py --fetch-semantic-config`, 809 bytes, public) into
`$MP3D_SCENES_DIR/mp3d/`, and the preflight refuses a ground-truth run without it.
It changes nothing a service run sees: navmesh, RGB, depth and poses are
identical with and without it.

**The label table** (`../ground_truth/mp3d_categories.py`), and where each part
comes from:

| Part | Source |
| --- | --- |
| The 21 goal classes and their mpcat40 ids | `objectnav_mp3d_v1`'s `category_to_mp3d_category_id`, equal to Matterport's `metadata/mpcat40.tsv` (checked at preflight) |
| Each instance's raw name and mpcat40 class | the scene's `.house` `C`/`O` lines, read by habitat-sim |
| Which instances are a scene's goals | the episodes' `goals_by_category[...].object_id` (= `.house` object index = rendered id; all 1,316 val goals checked) |
| Context words (doors, stairs, appliances, ...) | mpcat40 class where it is one word (door, stairs, mirror, curtain), else every raw spelling Matterport's `metadata/category_mapping.tsv` cleans to the word |

Tiers: the publisher's goal ids first (an instance of a goal class the episodes
do not list is not reported, as on HM3D); then, in a scene with no episodes of a
class, its instances by mpcat40 name; context words never land on a goal-class
instance. Object 0 renders as background and is never reported (no val goal is
object 0).

**What the official classes contain** (raw names of the 1,316 val goals): `table`
includes desks, side and coffee tables; `chest_of_drawers` is mostly nightstands;
`cushion` mostly pillows; `stool` includes ottomans; `bed` includes headboards;
`shower` goals are mostly shower walls and floors; `tv_monitor` (4 goals) includes
a bulletin board. And unlisted same-class instances are common for `picture`
(253 against 114 goals) and `cabinet` (37 against 125): they are not reported.

## 1. Setup & downloads

### 1.1 Environments

Identical to HM3D's (see `../hm3d/README.md` §1.1): the habitat-sim 0.2.4 conda
environment (`HAB_PY`; the launcher finds `~/miniconda3/envs/objnav-habitat` or
`~/miniconda3/envs/habitat` itself), the detector venv (`DETECT_PY`,
`~/.venvs/objnav-detector`), Ollama, FFmpeg for recordings. The lightweight
test venv needs neither simulator nor GPU.

### 1.2 Datasets

```bash
# Episodes: public, fetched by the launcher when absent, or by hand:
"$HAB_PY" -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.assets --fetch-episodes --check
#   -> ~/datasets/objectnav/mp3d/v1/{train,val,val_mini}/

# Scenes: licensed by Matterport. Sign the terms of use (https://niessner.github.io/Matterport/),
# request the Habitat task download (mp3d_habitat.zip, 15 GB, 90 scenes) and unpack it so that
#   ~/datasets/scene_datasets/mp3d/<scene>/<scene>.glb  (+ .navmesh, .house, _semantic.ply)
# Then verify:
"$HAB_PY" -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.assets --check
"$HAB_PY" -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.assets --instructions
```

`DATA` (default `~/datasets`) is the root; `MP3D_EPISODES_DIR` and
`MP3D_SCENES_DIR` override the two halves.

### 1.3 Model weights

As HM3D: `$MODELS/yolov8x-worldv2.pt` (YOLO-World), the Ollama models named by
`LLM_MODEL` / `LLM_REASONING_MODEL` (pulled by the launcher when
`OLLAMA_MODE` is `docker` or `native`).

## 2. Single run & video recording

```bash
mp3d/run_benchmark.sh --preflight                                 # services + data + configuration, no episode
mp3d/run_benchmark.sh --scene 2azQ1b91cZZ --limit 1 --record      # one recorded episode
mp3d/run_benchmark.sh --scene pLe4wQe7qrG --limit 3 --record --save-frames
"$HAB_PY" -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.smooth_replay runs/mp3d_v1_pLe4wQe7qrG_<stamp>
```

Without the launcher, `mp3d.run` is the CLI (`--help`): `--episodes-dir`,
`--scenes-dir`, `--detector-url`, `--scenes`, `--limit`, `--episode-ids`,
`--category`, `--record`, `--validate-starts`, `--exclude-unreachable`,
`--resume`, `--preflight`, `--print-vocabulary`. The method switches
(`--agent`, `--explorer`, `--policy-config`, `--segmentation`) are the shared
ones.

**Strict standard inputs (use for FIX2).** Run both comparison arms with
`mp3d.run --standard-inputs --perception service --detector-backend grounding_dino`.
Use the Python entrypoint, not `run_benchmark.sh`: the latter provisions YOLO
or the simulator oracle. Start the existing [detector service](../../../mapping/scene_graph/serve/README.md)
with `--backend grounding_dino`, the arm's `--print-vocabulary`, and pass its
port via `--detector-url`. A mismatched backend fails preflight; there is no
YOLO or oracle fallback.

The policy and action converter see RGB, clipped depth, the goal category,
start-relative 2-D GPS and compass. Camera tilt follows LOOK actions. Height
starts at zero; translated forward steps align consecutive RGB-D frames at
the measured planar poses. Ambiguous or unmeasured strides add no height
(`rgbd_height` counts them). Raw depth holes are not filled before clipping.
Only the evaluator sees world altitude, real episode identity and goal
viewpoints for scoring. Answer replay and world-frame recordings are refused.

## 3. The full published validation split

```bash
mp3d/run_benchmark.sh --jobs max                 # 11 scenes, as many at once as fit; ~200 episodes each
mp3d/run_benchmark.sh --status runs/mp3d_v1_val_<stamp>
```

The result is `runs/mp3d_v1_val_<stamp>/campaign_summary.json`: SR, SPL,
SoftSPL and DTG over every scored episode, `complete: true` only for the whole
split, `campaign_metrics.csv` per scene, and in the summary the split per goal
category (`by_category`) and the same rows re-scored at ApexNav's 0.2 m
(`apexnav_radius`). Each scene's `comparison.md` puts our row under the papers'
rows at both success radii.

### Sharded: no scene becomes the tail, and the LLM is spread over servers

One process per scene makes the campaign as long as its slowest scene. With
`--shard-episodes N` every scene is cut into shards of at most N episodes
(`mp3d.run --shards K --shard-index k`: the publisher's order strided, nothing
dropped or repeated), each its own process writing `<root>/<scene>/shard_<k>/`;
when a scene's shards have all finished, `report.merge_runs` writes the scene's
own directory from them, so the aggregate is unchanged.

```bash
S=runs/gt_oracle_mp3d_2195ep_X_support; mkdir -p $S; echo 14 > $S/jobs
OLLAMA_MODE=native LLM_BASE_URL=http://127.0.0.1:11435 OLLAMA_NUM_PARALLEL=4 HABITAT_VRAM_MIB=1400 \
LLM_ANSWERS_RECORD=$PWD/$S/llm_answers \
mp3d/run_benchmark.sh --perception ground-truth --shard-episodes 10 --jobs 14 --jobs-file $S/jobs \
    --llm-servers 3 --output runs/gt_oracle_mp3d_2195ep_X
mp3d/run_benchmark.sh --status runs/gt_oracle_mp3d_2195ep_X     # one screen: done/total, SR/SPL, throughput, ETA, per scene
```

* **The pool** (`shard_pool.py`) starts a shard only while the card's used VRAM
  plus `HABITAT_VRAM_MIB` (and that again for every shard started in the last
  two minutes) stays under `VRAM_CAP` (0.88), 20 s apart. VRAM never pauses or
  stops running work. The number at once is `--jobs`, overridden live by the
  integer in `--jobs-file`; lowering it lets running shards finish, `0` drains
  the pool for a resume under new settings.
* **The LLM servers.** One Ollama server answers about 0.7-0.8 requests/s
  whatever its slot count: measured 2026-11-05 on 120 recorded objnav prompts
  (Ollama 0.21.1, qwen2.5:3b, 8,192 context): 1 server x 4 slots 0.81/s, x 16
  slots 0.71/s, 2 servers x 8 slots 1.32/s. The time goes to a per-request
  server-side cost of about 1.4 s, not to the GPU. So `--llm-servers N` starts N native servers on
  consecutive ports from `LLM_BASE_URL`'s, warms each at the run's context
  window, and deals the shards over them (a started shard keeps the server its
  `run.json` froze). The merge compares the method without the server's
  address; the merged `run.json` lists every address under `llm_base_urls`.
* **Record the LLM answers outside the root** (`LLM_ANSWERS_RECORD`): the
  aggregate reads every subdirectory of the root as a scene, so a store inside
  it makes the summary `complete: false`.
* `--output <root>` resumes: merged scenes and finished shards are kept, started
  shards continue (`--resume`), the rest start.
* **The stall watchdog runs on shards too** (`--stall-minutes N`, default 30;
  since 2026-11-11): a shard whose `live.json` / `progress.json` /
  `episodes.jsonl` / console log have not changed for that long is killed with
  its session and recorded as exit -9 (`shard_pool.run_pool`); its slot goes to
  the next shard, its scene stays unmerged, and `--output <root>` continues it
  from its last finished episode.
* **`--record-log-only`**: every episode's `steps.jsonl` (pose, action, the
  method's snapshot and the command of every decision), `trajectory.csv`, map
  journal and `metrics.json` under `<shard>/recordings/<key>/`, and NO video --
  no dashboard frame is rendered, no FFmpeg is needed. It is what
  `single_storey_failures.py` (which also reads a merged scene's `shard_*/`
  recordings) and `review_recording.py` read; about 33 KB a step, gzip ~9:1. A
  video of any episode is re-made afterwards by replaying it with its recorded
  answers. `--full-records` beside it keeps the policy's whole per-episode
  report (its event logs included) in `episodes.jsonl`, ~100-300 KB a row.
* **`resource_monitor.py`** (`record out.csv --interval 15`, `summarize out.csv`)
  samples GPU utilisation, VRAM, CPU, RAM, load and the live worker count while
  a campaign runs, for the report's utilisation line.
* **`storey_report.py`** (`stairs-off=runs/A stairs-on=runs/B`): SR / SPL /
  DTG overall and on the same-storey against the cross-storey episodes (a goal
  view point within 0.5 m of the start height, entry 043's rule, and the level
  survey's `start_level == goal_level` as a second reading), per category and
  per category by storey, paired against the first arm (bootstrap dSR / dSPL,
  McNemar, flips), and the storey transitions per episode: the floor atlas's
  `floor_arrival` events and completed stair traversals from the full records,
  and the settled-level changes of each recording's trajectory, with how many
  cross-storey episodes ended on the goal's storey.

### A 14B in both roles on the 4090 (measured 2026-11-11)

`qwen2.5:14b-instruct` at 4 request slots and an 8,192-token context takes
15.1 GB (8.1 GB weights, 6.0 GB f16 KV cache, 0.3 GB compute). Unconstrained it
answers about 0.5 requests/s with 1.2k-token prompts and 400-token answers (203
tokens/s aggregate at 4 concurrent, 88 tokens/s single-stream), but **the
client asks Ollama for `format: json`, and the JSON grammar's sampling is CPU
work serialised in Ollama's runner**: with 150-token answers the same server
answers 0.93 requests/s without the format and 0.36 with it (33 against 48
tokens/s per stream plus a fixed cost of some seconds a request); 8 slots give
0.39. In the campaign the rate was ~29 answers/min (0.5/s) with 7 workers and 4
slots, with 12 workers and 4 slots, and with the KV cache in q8_0 -- so the LLM
is saturated by 7-8 renderers, more workers only queue (mean 8.4 requests in
flight at 12, p50 latency 13 s), and the card's compute stays ~40 % busy while
its memory is full. One MP3D ground-truth renderer takes 270-1,180 MiB by scene
(~820 mean), so a 0.90 cap holds 7-8 beside the LLM at Ollama's defaults; the
campaign runs ~110 episodes/h (~16 answers an episode).

### Two models under one prompt, one command: `run_gt_3b_then_14b.sh` (2026-11-19)

The model comparison on the full val split under ground-truth perception:
`qwen2.5:3b-instruct` in both LLM roles, then `qwen2.5:14b-instruct`, both asked
under the 3B's prompt version `facts-qwen2.5-3b-v1` (digest `2d025f01...`) so
that only the model differs. The 14B asked under the 3B's prompt is recorded
(`node_oracle.model.prompt_tuned_on_it: false`), never refused.

```bash
mp3d/run_gt_3b_then_14b.sh --detach     # start, or RESUME after any interruption (the same command)
mp3d/run_gt_3b_then_14b.sh --status     # per stage: smoke, rows, live shard progress and ETA, governor, commits
mp3d/run_gt_3b_then_14b.sh --stop       # stop for good (STOP file + TERM; the launcher stops shards and servers)
```

Per stage: checks (branch `feat/objnav-habitat-mp3d-nadav` containing
`a13214e2`, the registered prompt's digest, both models in the native store --
pulled if absent --, `nvidia-smi`, no stale launcher), a 3-episode smoke (the
first episode of `pLe4wQe7qrG`, `zsNo4HB9uLZ`, `oLBMNvg9in8`: 3 rows, no agent
error, the digest and model in `run.json`, answers recorded from that model),
the sharded campaign (shards of 10; after each launch: every Ollama server
answers, workers alive, the first `run.json`'s `node_oracle.prompt` digest), a
relaunch-to-resume when a launch ends short of a complete split, and finally
`results_summary.py` into `mp3d/results/<campaign>_stage<N>_<model>/` (SR and
SPL overall and per category, episodes, model, prompt version and digest,
source commit, start and end times), committed and pushed -- never forced; a
failed commit or push is logged and the next stage starts. Its own Ollama
servers listen from port 11440, so the resident 11434/11435 are left alone.

Parallelism, from the measurements above (target <= 90 % of GPU, VRAM, CPU and
RAM): the 3B on **2 servers x 5 slots, <= 16 workers** (each server's JSON
sampling is serial, so a second server is worth more than slots); the 14B on
**1 server x 4 slots, <= 7 workers**. The pool's VRAM gate (`VRAM_CAP` 0.88,
850 MiB a renderer) delays starts; `jobs_governor.py` lowers the live jobs file
when a 2-minute mean of CPU, RAM, VRAM or GPU compute passes 90 % and raises it
back after 30 calm minutes.

Logs, under `runs/mp3d_v1_gt_3b_vs_14b/`: `support/orchestrator.log` (every
check and decision), `support/stage<N>_launcher.out`, `stage<N>_commands.txt`
(the exact environment and command of every launch),
`stage<N>_utilization.csv` (`../utilization_log.py`, 15 s),
`stage<N>_governor.csv`; per stage root the launcher's `run.log`,
`preflight.json`, `gpu_plan.json`, `source-commit.txt`, `source-changes.diff`,
`ollama*.log`, per scene `run.json` and full `episodes.jsonl`, per episode
`steps.jsonl` + `trajectory.csv` + map journal (`--record-log-only`); and beside
each root `<root>_llm_answers/` (every LLM request -- system and user prompt,
model, episode -- and its reply).

### The fixed single-storey set (the study of 2026-11-10)

The method's single-storey potential is measured on one fixed list of episodes,
re-run after every change, from a frozen copy of the source:

```bash
mp3d/run_single_storey.sh baseline --jobs 3                      # the current code, every LLM answer recorded
mp3d/run_single_storey.sh flat_p --policy-config mp3d/sets/policy_flat_p.json   # the oracle ablation on the same episodes
# a later arm records into its own store and REPLAYs the earlier ones (two concurrent runs must not share a record dir)
STORE=$PWD/runs/ss_fix_wedge_llm_answers REPLAY=$PWD/runs/single_storey_v1_llm_answers \
    mp3d/run_single_storey.sh fix_wedge --policy-config mp3d/sets/policy_fix_wedge.json --jobs 2
"$HAB_PY" -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.single_storey_report \
    baseline=runs/ss_baseline flat-p=runs/ss_flat_p                # SR, SPL, per-category SR, paired flips
"$HAB_PY" -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.single_storey_failures runs/ss_baseline
```

The per-fix arms of the 2026-11-10 study are the configs under `sets/`:
`policy_fixes_off.json` turns every single-storey fix off (the baseline's
behaviour under today's perception), `policy_fix_{wedge,dining,shape}.json`
turn one on at a time; no config is every fix on. (`policy_fix_closing.json`
-- the raised target's steps after a decided STOP and the frontal standoff --
was deleted on 2026-11-16 with the two rules it switched; the other configs
lost their `target_closing` block the same day, and a config that still names
those settings is refused.) The two labeller rules
(`dining`, `shape`) are off by default since 2026-11-11 -- their configs turn
them on for a comparison, nothing else does.

* **The set** is `sets/single_storey_flat_v1.json`: 180 same-storey episodes
  drawn (seed 17, uniform) from the 1,281 val episodes that start on a storey,
  whose nearest goal view point lies on it within 0.2 m of the start's height,
  whose shortest path never climbs or drops 0.2 m, and whose scene is not
  split-level (x8F5xyUWy9e, X7HyMhZNoso, EU6Fwq7SyZv are out). `single_storey_set.py`
  regenerates it from the shipped level survey `sets/mp3d_val_levels.csv`
  (`hm3d/episode_levels.py` over MP3D val); the `.meta.json` beside it holds the
  rules and the per-scene / per-category counts. Change it only on purpose:
  every comparison made on it depends on its being the same list.
  The [GT-only frontier VLM vs. room LLM comparison](results/gt_rpt_pair_single_storey_v1_seed17/summary.md)
  reports all 180 matched starts, per-episode metrics, and paired uncertainty.
* **`run_single_storey.sh <name>`** rsyncs the tracked source into
  `~/GIT/TheAgency_snapshots/<name>/` once and runs the launcher from there (a
  scene child imports the repository at its own start, so a campaign that runs
  for hours while the tree is edited would mix two methods), with ground-truth
  perception, `--record`, the resident Ollama, and **one LLM answer store for
  every run of the study** (`runs/single_storey_v1_llm_answers`,
  `LLM_ANSWERS_RECORD`): a question an episode has already had answered gets the
  same answer in every later run, so two runs part only where a change makes
  them ask something new. `--resume` continues an interrupted campaign;
  `--policy-config` passes a JSON of `RPTSettings` overrides.
* **`--stall-minutes N`** (campaign, default 30): a scene child whose
  `live.json` / `progress.json` / `episodes.jsonl` / console log stop changing
  for that long is killed with its session and recorded as exit -9 -- a worker
  that lost its main thread keeps its CUDA threads and never exits
  (`LESSONS.md` 2026-11-09); `--output <root>` then resumes the scene.
* **`single_storey_report.py`** tabulates every campaign named against the
  first (SR, SPL, SoftSPL, DTG, steps, STOP / limit, wrong STOPs within 1 m,
  the paired dSR and dSPL with bootstrap intervals, the exact McNemar p, the
  flips) and the per-category and per-scene SR side by side, over the episodes
  all of them ran. **`single_storey_failures.py`** reads each failure's
  recording and the published goals: the STOP's reason, the agent against the
  view points, every lock's first box and memory, a first mechanism tag, with
  the ground-truth sensor's phantom ids (`gt_phantom_*`) counted apart from the
  method's failures; a near-miss STOP is also read against the goal's `.house`
  box (`--scene-dir`): the generator's own distance, how far beside the
  object's width the agent stands and how far off its normal -- `beside`,
  `in_band` or `far`. `--locks` dumps every lock with its visible extent (the
  sliver data); the labeller tally covers every episode.

### The same set with no GPU and no model: a paired check of a change (since 2026-11-16)

A change to the closing, the planner or the map is checked on the same 180
episodes before and after it, with nothing else differing between the arms --
and without the GPU, which is usually taken:

```bash
# arm "before": the code of a frozen copy of the commit before the change (rsync of the tracked tree)
"$HAB_PY" -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.cpu_stub_campaign \
    --output runs/cpu_ab/before --tree ~/GIT/TheAgency_snapshots/before
# arm "after": this tree (snapshot it too if it will be edited while the arm runs)
"$HAB_PY" -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.cpu_stub_campaign --output runs/cpu_ab/after
"$HAB_PY" -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.stuck_report \
    before=runs/cpu_ab/before after=runs/cpu_ab/after          # refused steps, closing counters, identical trajectories
"$HAB_PY" -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.single_storey_report \
    before=runs/cpu_ab/before after=runs/cpu_ab/after          # SR, SPL, per-category, the flips
```

* **`cpu_stub_campaign.py`** runs one process per scene with ground-truth
  perception, the frontier explorer, seed 17 and lean rows, under Mesa's
  llvmpipe (`--software-render`, `/dev/dri` hidden in a user namespace), and
  starts a scene only when its RAM is free (`ram_gate.RamGate`: 2-6 GiB a scene, a
  4.5 GiB reserve) -- an arm takes about 3.5 hours on a 30 GB laptop, two
  arms side by side about 5. `--only` runs a subset, `--shard N` cuts long
  scenes, and what follows `--` goes to every scene's `mp3d.run` (`--
  --policy-config rule_off.json`: an arm with one rule switched off).
* **`../stub_llm.py`** stands in for the language model: every room is
  `living_room` at 0.8 and the nodes of an oracle prompt get an equal share
  of 90 %. It reads the node ids off the prompt and nothing else, so a change
  to the prompt's wording leaves its answers, and a check's arms, as they
  were; the frozen configuration names it (`method.llm_identity["stub"]`).
  **The numbers of such an arm are not results of the method** -- the
  stand-in orders the rooms by travel cost and exploration state alone --
  only the paired differences are.
* **`stuck_report.py`** is the paired table of what the outcome does not
  show (refused forward steps, the closing's releases, relaxed standing
  points, blind verification steps) and the pairing's own check: with a
  deterministic stand-in, an episode in which the change never acted must be
  the identical trajectory in both arms (same steps, same count of every
  action, same path length, same place at the end). On 2026-11-16 all 123
  episodes in which neither removed closing rule had acted were identical.
* **One change per arm.** A change that is a setting is isolated by an arm
  of its own (`-- --policy-config`), run only on the episodes in which the
  arms on either side of it differ, plus controls: where they are identical
  the change did not act, and the arm in between is the same trajectory. A
  later root overrides an earlier one in both reports
  (`after=runs/x/after,runs/x/rerun`), which is how a partial re-run is read.
  The check of 2026-11-16, in two rounds. In the morning, four arms, each
  differing from the one before it in one item of that day's change:

  | per episode (180) | before | no evaluator-shaped rules | + blind-step fix | + 0.20 m retry clearance |
  |---|---|---|---|---|
  | success rate | 78.9 % | 74.4 % | 73.3 % | 71.1 % |
  | SPL | 0.346 | 0.332 | 0.325 | 0.322 |
  | refused forward steps | 7.95 | 7.87 | 6.79 | 5.92 |
  | won / lost against the arm before (exact McNemar p) | -- | 0 / 8 (0.008) | 0 / 2 (0.5) | 2 / 6 (0.29) |
  | trajectories identical to the arm before | -- | 124 | 175 | 138 |

  The last two changes were withdrawn on those numbers (the blind-step fix
  to be handled on its own; the retry clearance stays the body radius), so
  the tree's base is the second column. In the evening the STOP criterion
  was measured on it (`target_closing.stop_within_m`, `stop_measure`; the
  runtime README has the rule), again one change an arm:

  | per episode (180) | STOP on the deciding frame (the base) | + the walk, `planar` 1.0 m | + a decimetre inside the zone, `planar` 0.9 m | + MP3D's measure, `euclidean` 0.9 m (the default) | `euclidean` 1.0 m |
  |---|---|---|---|---|---|
  | success rate | 74.4 % | 77.8 % | 80.6 % | **82.2 %** | 80.6 % |
  | SPL | 0.332 | 0.341 | 0.350 | **0.354** | 0.352 |
  | failed STOPs (of 158) | 24 | 18 | 13 | 10 | 13 |
  | won / lost against the base (exact McNemar p) | -- | 6 / 0 (0.03) | 11 / 0 (0.001) | 14 / 0 (0.0001) | 11 / 0 (0.001) |
  | trajectories identical to the base | -- | 145 | 77 | 64 | 115 |

  For reference, on the same base: the approach as it was at `f257a0ce`
  (steps under a RAISED target only, sized on recorded STOPs) without its
  frontal standoff is 79.4 % / 0.348 -- 9 won, none lost -- and with the
  standoff 78.9 % / 0.346; the criterion wins the same nine and five targets
  on the floor.

  The partial arms (the two `planar` ones and `euclidean` 1.0 m) were run on the
  episodes in which they can differ from the base -- a STOP decided at or
  beyond that distance by that measure, which the full arm's `stop_decision`
  record gives for every criterion at once -- and on controls.

  The stand-in's numbers are not results of the method; the differences are
  what each item moved (CHANGELOG of 2026-11-16).
* Keep the arms. The check of 2026-11-15 was run from a scratch folder and
  its launcher was not in the repository; its second arm could be reused a
  day later only because the rows had been kept and the launcher, rebuilt
  here, reproduced them (33 of 33 trajectories on two scenes).

### Freeze, then evaluate (for a number you intend to publish)

```bash
"$HAB_PY" -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frozen_eval freeze \
    --lock locks/mp3d_v1_val.json --note "developed on Gibson val and HM3D v1 val; MP3D never run before this freeze" \
    -- --episodes-dir ~/datasets/objectnav/mp3d/v1/val --scenes-dir ~/datasets/scene_datasets --detector-url http://127.0.0.1:18093
"$HAB_PY" -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frozen_eval run \
    --lock locks/mp3d_v1_val.json -- --episodes-dir ... --scenes-dir ... --detector-url ... --output runs/mp3d_frozen
```

The lock pins the sources, the built policy, the dataset manifest, the runtime
versions, the protocol and the ordered selection; `run` refuses any drift and
any selection but the complete split.

### Reading the numbers

* **SR / SPL** are what every MP3D paper reports; both are means over all
  2,195 episodes, failures included. **DTG** is habitat-lab's
  `distance_to_goal` (geodesic to the nearest view point); **SoftSPL** is
  supplementary.
* **Two success radii.** Ours is the official 0.1 m. ApexNav's released
  configs use 0.2 m; `report.py` re-scores the *same rows* at 0.2 m (which can
  only add successes) so a like-for-like row exists under their table. Both
  tables and the number of episodes that flip are in `comparison.md`.
* **`complete`** in `campaign_summary.json` and `full_split_completed` in
  `audit.json` are the only things that make a number a benchmark result.

## If something refuses to start

* *"the MP3D val installation is incomplete"* — the launcher printed the
  problems; `assets.py --instructions`.
* *"Only N of M checked starts reproduce the publisher's own geodesic"* — the
  navmesh check (`VALIDATE_STARTS`). On the published release every one of
  the 2,195 starts is reachable and 2,191 reproduce the publisher's number to
  1 mm (measured 2026-11-04, habitat-sim 0.2.4), so a failure here means the
  scenes are not the ones the episodes were generated on, or the protocol's
  `navmesh` was changed.
* *"the detector at ... serves another vocabulary"* — a Gibson or HM3D detector
  is on the MP3D port; set `DETECTOR_PORT`.
* *"Missing .../mp3d.scene_dataset_config.json"* (ground-truth perception) —
  `assets.py --fetch-semantic-config`; the launcher does it itself.
* *"... lack their Matterport3D annotations"* — a scene's `.house` or
  `_semantic.ply` is missing; both ship in `mp3d_habitat.zip`.

## Protocol reference

Every field of `MP3DProtocol` and its source is tabulated in
[`PROTOCOL_AND_TUNING.md`](PROTOCOL_AND_TUNING.md), with the measured navmesh
evidence and the deviations we name rather than apply.

## Files

| File | Role |
| --- | --- |
| `run_benchmark.sh` | the one-button launcher (data → services → preflight → campaign → reports) |
| `protocol.py` | every MP3D number, versioned; `MP3D_V1`, `protocol_for`; `GOAL_ZONES` -- where the generator put a goal's view points (1.0 m from the object's box in 3-D from the floor), from which the method's STOP criterion is derived |
| `dataset.py` | the published release: episodes (sharded, or val_mini's single file), goals, scene assets, semantic assets and config, manifest |
| `env.py` | `MP3DEnv`: the shared `../habitat/env.py::HabitatObjNavEnv` (reset, step, measure, start validation, the oracle hand-off) named for MP3D, with the one MP3D override -- an instance is named by both its `.house` category and its mpcat40 class |
| `run.py` | the MP3D `parser`, `prepare` (preflight) and `ground_truth_issues`; `main` is the shared `../habitat/entrypoint.py::run_main`, and the method's defaults below `--policy-config` the shared `method_defaults(protocol)` |
| `campaign.py` | one process per scene, the aggregate, the stall watchdog (`--stall-minutes`); reuses `../scene_pool.py`, `../smoke_plan.py` and `../campaign_common.py` |
| `sharded_campaign.py` | `--shard-episodes`: every scene as shards on the pool, each scene merged when its shards finish |
| `shard_plan.py` | the shards (interleaved across scenes), their LLM servers, the plan file, the per-scene merge |
| `shard_pool.py` | the VRAM-gated pool with a live worker cap; VRAM only ever delays a start |
| `campaign_status.py` | `--status` of a sharded root: done/total, SR/SPL, shards running, throughput and ETA, per scene |
| `assets.py` | installation check, public episode fetch, scene instructions |
| `report.py`, `sota.py` | `comparison.md` / `audit.json`, the 0.2 m re-scoring, the transcribed paper rows |
| `frozen_eval.py` | freeze a configuration, run the published split under it |
| `single_storey_set.py`, `sets/` | the fixed single-storey evaluation set (180 same-storey episodes in the flat houses) and the level survey it is drawn from |
| `run_single_storey.sh` | a campaign on that set from a frozen source snapshot, one LLM answer store for the whole study |
| `single_storey_report.py`, `single_storey_failures.py` | baseline-versus-steps table (paired); per-failure mechanism from the recordings, the lock / sliver data, the labeller tally |
| `cpu_stub_campaign.py`, `ram_gate.py`, `stuck_report.py`, `../stub_llm.py` | the paired before/after check on that set with no GPU and no model: the CPU launcher, the pool's start gate on free RAM (the first pending scene that fits), the stuck-indicator table with the identical-trajectory count, the stand-in for the language model |
| `smooth_replay.py` | visualization-only smooth replay of a recording |
| `run_gt_3b_then_14b.sh`, `results_summary.py`, `jobs_governor.py`, `results/` | the one-command 3B-then-14B ground-truth comparison (section 3): checks, smoke, sharded campaign, resume; the committable per-stage summary; the live-jobs governor that keeps the machine under 90 % |
| `../ground_truth/mp3d_categories.py` | the ground-truth perception's MP3D table (mpcat40 goal classes, context words) |
| `../tests/test_mp3d*.py` | the adapter without Matterport3D, habitat-sim or a GPU (`test_mp3d_ground_truth.py`: the oracle path) |
