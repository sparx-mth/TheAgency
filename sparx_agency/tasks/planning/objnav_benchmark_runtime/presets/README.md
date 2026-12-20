# Policy presets

Named `--policy-config` files (JSON objects of `RPTSettings` overrides) and the services each one needs.
A launcher selects one with `--preset <name>` (`mp3d/run_benchmark.sh`); the file can also be passed to any
entrypoint's `--policy-config` by hand.

| Preset | Policy config | Detector service | Segmenter |
|---|---|---|---|
| `pigeon` | `pigeon.json`: `target_closing.method = "pigeon"`, `segmentation = true` | `--backend pigeon` (YOLOv7-E6E + OWLv2, `serve/configs/pigeon_mp3d.json`) | MobileSAM |
| `pigeon-legacy-closing` | `pigeon-legacy-closing.json`: `target_closing.method = "legacy"`, `segmentation = true` | the same | the same |
| `ascent` | `ascent.json`: `target_closing.method = "ascent"`, `segmentation = true` | Native ASCENT host: D-FINE-X, GroundingDINO, BLIP-2 and RAM++ | MobileSAM on the same host |
| `ascent-legacy-closing` | `ascent-legacy-closing.json`: `target_closing.method = "legacy"`, `segmentation = true` | the same | the same |

All four named presets require the **existing** frontier VLM endpoint (`LLM_BASE_URL`, `LLM_MODEL`); they never start an Ollama replica. Use the same `LLM_NUM_CTX=8192`, model, partition, seed and episode IDs for paired runs. PIGEON shares the VLM for its checks. ASCENT never does. Neither paper detector needs YOLO-World weights.

## `pigeon`

The perception, object memory, verification and STOP of PIGEON (arXiv 2511.13207, `pechpo/pigeon` at
`4640ab7`) under this repository's own exploration (frontier clustering, frontier VLM scoring, RPT*, Hybrid A*),
which the preset does not change.

- Every constant is a default of `closing/pigeon_settings.PigeonClosingSettings` (and, nested under `fusion`,
  of `core/mapping/objects/pointcloud_fusion/settings.FusionSettings`). The preset file overrides none of
  them; the run record (`run.json`, `method.adaptation.target_closing.pigeon`) states them all.
- To change one for an experiment, copy the file and add it under `target_closing.pigeon`, for example
  `{"target_closing": {"method": "pigeon", "pigeon": {"final_check": {"enabled": false}}}}`.
- It needs the `pigeon` detector backend (the pre-STOP check re-detects the target on stored frames through
  the service's `/detect/recheck`), a segmenter and the visual agent (`--agent rpt`). Each is refused loudly
  when missing.
- It needs a vision-language server whose context window holds several camera frames in one request: four
  views before a STOP, and two maps with four views when the agent stagnates. The launcher asks for
  `LLM_NUM_CTX=8192` under this preset (the frontier scorer's default is 4096, which four 640x480 frames
  overflow for `qwen2.5vl`), and the policy factory sends the largest such request once at start-up
  (`closing/pigeon_verifier.probe`): a server that cannot take it stops the run there, instead of every final
  check failing quietly later.
- It keeps every frame of an episode (RGB and depth, about 2.1 MB a step at 640x480; at most about 1.1 GB at
  the 500-step limit, released at the next reset).
- The target boxes are not deduplicated. Only OWLv2 stair proposals are merged in normalized coordinates before score gates. The ablation uses the same class scope and per-box mask prompts. Ten invalid candidate replies invalidate the episode rather than silently dropping the confusers. The geometric stagnation test precedes target STOP; last-step STOP takes precedence over spawn recovery.

## `pigeon-legacy-closing` (the ablation)

The same detector pair and masks with `closing/target_closing.TargetClosing`, the closing every other run of
this repository uses: what the PIGEON memory, verification and STOP rules add is the difference between the
two presets on the same starts. `target_closing.method` is the one switch; `"legacy"` is its default.

## `ascent` and `ascent-legacy-closing`

These presets compare **perception and target closing**, not the complete published navigation systems.
They retain this repository's frontier clustering, frontier VLM scoring, RPT* and Hybrid A*.
The legacy ablation consumes native boxes and masks but retains `TargetClosing` and its own initialization.
Both arms need the [native setup and validation guide](../mp3d/ascent_native/README.md), not the standalone
`/detect/scoped` probe. Use a fresh output directory. A historical 0.2.4 run is not a paired control.
The default arm runs `Ascent_Policy.act()` on Lab sensors. RPT owns `_explore`, including same-step
rejection, and chooses non-target camera and stair movement. Native initialization, target alignment,
target actions, post-navigation history overrides and last-budget STOP still apply. RPT safety and
exploration-exhaustion stops are not target confirmations. See `method.target_closing.trace` per step.

### Source and parity

Gong et al., [*Stairway to Success*](https://arxiv.org/abs/2505.23019), implementation details p. 4 and detector ablation Table VI.
Constants are from [ASCENT `8f7bbf90`](https://github.com/Zeying-Gong/ascent/tree/8f7bbf906c84) (MIT)
and its [pinned VLFM `584ed560`](https://github.com/bdaiinstitute/vlfm/tree/584ed56008754fde7997d904983607def8328322), not fitted on the smoke episode.

| Stage | Reference rule and upstream location |
|---|---|
| Wire | `model_api/server_wrapper_out.py:59–92`: OpenCV JPEG 90 on the unmodified RGB array, base64 JSON, `IMREAD_ANYCOLOR`. No channel reversal at either end. |
| Caption | `ascent_policy.py:405–412`, VLFM `habitat_policies.py:29–51`: 21 goal rows in task-ID order; expand `\|` aliases with ` . ` and end in ` .`. The main DINO query appends ` stair .`. `ascent_vocabulary.py` contains all rows. |
| Boxes | `map_controller.py:694–721,782–791`; VLFM `base_objectnav_policy.py:390–391`: D-FINE server >0.40, policy ≥0.80, open-set ≥0.40, stair ≥0.60. Only mixed table retries without stair on closed miss. No photograph alias, picture retry or competing stool veto. Mask targets and stairs separately at float pixel xyxy. |
| Cloud | `mapping/object_point_cloud_map.py:69–125,205–219,260–286`: erode each mask five times; sample at most 5,000 points without replacement; keep the largest non-noise Open3D DBSCAN cluster (0.20 m, 100 points). Mark cells before the ≤0.5 m camera-distance exclusion. Store four-column arrays by goal name and floor, not instance tracks. |
| Reliability | Same file `:83–98,151–199,337–365`: optical depth >95% of the sensor maximum is provisional. The entire group is provisional if its mask is wholly in an outer horizontal third and reaches the outer 5%. Prefer trusted points. On an answered frame, prune every provisional group with any point in the horizontal FOV and within half the maximum range, **including groups just inserted**. Trusted replacements survive. The first observation initializes a new floor without adding an object. |
| Approach | Same file `:127–150`: walk to the nearest XY point, retaining the previous goal for shifts <0.1 m or for shifts <0.5 m when the new point is >2 m away. The terminal range is independent of this goal: XY range of the closest point in XYZ (`map_controller.py:845–866`). |
| Verification | `map_controller.py:540–562,771–776`: on a qualifying box while already approaching, read the preceding full unmarked view's BLIP-2 pretrain ITC for `Seems like there is a <target> ahead.` (`/` between aliases). Retry on later sightings until ≥0.15, then latch for the episode. No fresh box means no check. |
| STOP / release | `ascent_policy.py:888–939`: below 1 m, arrival means ≤0.60 m or a change from the stored near range <0.10 m. Confirmed arrival calls STOP; otherwise disable all marked 5 cm cells on this floor, clear clouds and resume exploration immediately. Not arrived: force forward, bypassing timeout. At ≥1 m use deterministic PointNav (including its STOP); after that call, ≥100 approach calls releases instead. |

The evaluator requires STOP strictly within 0.10 m geodesic of a published viewpoint, not a surface distance.

### Paired office selection

The frozen cohort is `mp3d/sets/gt_yolo_val50.json`, **not** the first 50 episodes. From the repository root, `scripts/run_gt_yolo_scene.sh --prepare-only --scene-id 2azQ1b91cZZ --seed 17 --episodes 50 --output <input-dir>` validates all ordered starts, rotations, targets and reachability without running the GT/YOLO comparison. Pass its 50 IDs as separate `--episode-ids` arguments to each `mp3d/run_benchmark.sh --preset … --scene 2azQ1b91cZZ` invocation. `--episode-ids-file` is campaign-only and expects a plain JSON list, not the cohort object. Use separate output directories and one arm at a time.
