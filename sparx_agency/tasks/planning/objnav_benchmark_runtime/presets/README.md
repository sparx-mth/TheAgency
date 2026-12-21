# Policy presets

Named `--policy-config` files (JSON objects of `RPTSettings` overrides) and the services each one needs.
A launcher selects one with `--preset <name>` (`mp3d/run_benchmark.sh`); the file can also be passed to any
entrypoint's `--policy-config` by hand.

| Preset | Policy config | Detector service | Segmenter |
|---|---|---|---|
| `pigeon` | `pigeon.json`: `target_closing.method = "pigeon"`, `segmentation = true` | `--backend pigeon` (YOLOv7-E6E + OWLv2, `serve/configs/pigeon_mp3d.json`) | MobileSAM |
| `pigeon-legacy-closing` | `pigeon-legacy-closing.json`: `target_closing.method = "legacy"`, `segmentation = true` | the same | the same |
| `ascent` | `ascent.json`: `target_closing.method = "ascent"`, `segmentation = true` | `--backend ascent` (D-FINE-X + GroundingDINO, fixed main MP3D caption; scoped picture retry) | MobileSAM |
| `ascent-legacy-closing` | `ascent-legacy-closing.json`: `target_closing.method = "legacy"`, `segmentation = true` | the same | the same |
| `ascent-multifloor-shadow` | `ascent-multifloor-shadow.json`: visual counterfactual reviews only | ASCENT + RedNet RGB-D | MobileSAM, separate stair and target clients |
| `ascent-multifloor` | `ascent-multifloor.json`: active terminal alternatives and verified signed flights | the same | the same |

All named presets require the **existing** VLM endpoint (`LLM_BASE_URL`, `LLM_MODEL`); they never start an Ollama replica. Use the same `LLM_NUM_CTX=8192`, model, seed and episode IDs for paired runs. The visual agent uses one client and one model; a PIGEON verdict cannot be cached as a frontier probability. `MODELS` selects the local detector root. Neither paper detector needs YOLO-World weights.

## Visual multi-floor comparisons (MP3D v1 only)

The default remains `ascent`. Both opt-in files pin `cognav_cc`, the anchored rigid lifecycle, no pruning,
no statistical priors and no strategic return. Shadow runs keep the original decision path and record recommendations;
only active mode may consume an entry authorization. Neither works with oracle perception or `--standard-inputs`.
See the [service setup](../../../mapping/scene_graph/serve/README.md#rednet-for-visual-floor-comparisons)
and [pairing requirements](../mp3d/README.md#visual-multi-floor-rpt).

For an isolated ablation, use a full copied config with `--detector-backend ascent`. `visual_multifloor.strategy`
selects `fixed200`, `exhaustion`, `geometric`, `semantic` or `terminal`. Only `terminal` permits a change to
`priors` (`ascent_floor`, `ascent_room`, `ascent_both`) **or** `allow_return=true`, never both.
Statistical arms read pinned training data, and room arms also make cached Places365 requests.
They are distinct from the prior-free treatment; never reuse a campaign directory across arms.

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
The legacy-closing ablation changes only the closing. Neither preset needs YOLO-World weights.

One start (not the 50-start office campaign):

```bash
LLM_MODEL=qwen2.5vl:3b mp3d/run_benchmark.sh --preset ascent --allow-shared-gpu \
  --scene 2azQ1b91cZZ --episode-ids 2azQ1b91cZZ/000077 --limit 1
```

Run from `objnav_benchmark_runtime/`. Point `LLM_BASE_URL` and `LLM_MODEL` at the **existing** vision service.
For Ollama the preset checks the external server; it neither starts a replica nor loads a separate BLIP-2 model.
`DFINE_MODEL`, `OPEN_MODEL` and `SAM_WEIGHTS` default to `native-vision/dfine_x_obj2coco.pth`,
`native-vision/groundingdino_swint_ogc.pth` and `mobile_sam.pt` under `MODELS`. `--allow-shared-gpu`
applies to the services as well as Habitat. The run record pins the checkpoints, actual inference caption,
closing method and VLM identity. Episode request labels are **output filters**, not the grounding caption.
See the detector runbook for the [original download URLs, SHA-256 values and native runtime setup](../../../mapping/scene_graph/serve/README.md#ascents-mp3d-detector-pair). Both ASCENT presets require those `.pth` releases and ASCENT's pinned model configs; stale services are refused. Start a new output directory rather than resuming or relabeling historical runs. Swin-T OGC runs on the native RGB dimensions: max-token box score >0.35, phrase tokens >0.25, no category averaging, extra top-k or NMS. Integer wire boxes, JPEG transport and the shared VLM remain repository choices.

**MP3D instance-closing adaptation (entry 058; not upstream parity):**

- Both arms decode the exact `photograph` phrase as `framed photograph` and emit the requested `picture` label. No substring matching. Only a scoped picture miss with a `framed` cue or subthreshold photograph can trigger one `picture`-only DINO pass on the same RGB. A retry must pass 0.40, overlap a cue at IoU ≥0.5 and not overlap a competing admitted box at that IoU. Shower/seating/COCO-only goals never take this retry. Stair results always come from the original caption.
- The ASCENT arm associates each measured mask cluster in 3-D and by reprojection into its box. Each floor-local ID owns its cloud, latest crop plus marked scene, and score. A new floor can retain its initial sighting. A switch, a significant gap, a failed route or a newer terminal view requires a new check; an absent box on the next action does not prevent checking a stored view. The VLM threshold remains 0.15; this is not a calibrated BLIP-2 cosine.
- Both XY steering and the XY range of the XYZ-nearest point come from that ID's recent geometry. ≤0.60 m remains a verified close STOP, including after a turn. In the 0.60–1.00 m band the <0.10 m stall rule needs the immediately preceding **emitted MOVE_FORWARD** along the target bearing and lack of progress toward the same measured point. A close-range box alone is never permission to STOP. These are policy ranges, not the evaluator's 0.10 m geodesic success rule.
- A box without usable geometry can get a bearing re-look, never a fabricated range. Repeated no-route, blocked-forward or in-place actions get one bounded lateral viewing route on observed reachable floor. If unavailable, release that candidate, not all the objects on the storey. Search can continue even after a high VLM score. Inspect `method.perception.detector_evidence`, `method.target_closing.trace` and the closing counters in the step log. The trace contains the first failed stage per box, verification source step/ID, route disposition, STOP gate, and the measured point and box behind its distance.

[Prepare-only matched controls and reports](../mp3d/ASCENT_PAIR.md). No performance gain has been measured for this adaptation.

### Source and parity

Gong et al., [*Stairway to Success*](https://arxiv.org/abs/2505.23019), implementation details p. 4 and detector ablation Table VI.
Constants are from [ASCENT `8f7bbf90`](https://github.com/Zeying-Gong/ascent/tree/8f7bbf906c84) (MIT)
and its [pinned VLFM `584ed560`](https://github.com/bdaiinstitute/vlfm/tree/584ed56008754fde7997d904983607def8328322), not fitted on the smoke episode.

The table below describes the **pre-fix port** and its source; the four adaptations above supersede the corresponding rows.

| Stage | Reference rule and upstream location |
|---|---|
| Caption | `ascent_policy.py:405–412`, VLFM `habitat_policies.py:29–51`: 21 goal rows in task-ID order; expand `\|` aliases with ` . ` and end in ` .`. The main DINO query appends ` stair .`. `ascent_vocabulary.py` contains all rows. |
| Boxes | `map_controller.py:694–721,782–791`; VLFM `base_objectnav_policy.py:390–391`: D-FINE ≥0.80, open-set ≥0.40, stair context ≥0.60. For the mixed table row, prefer a qualifying closed box; otherwise retry the 21-row caption without stair. Only matching target boxes are masked. |
| Cloud | `mapping/object_point_cloud_map.py:69–125,205–219,260–286`: erode each mask five times (3×3); sample at most 5,000 measured pixels without replacement; keep the largest non-noise DBSCAN cluster (0.20 m, 100 points). |
| Reliability | Same file `:83–98,151–199,337–365`: optical depth >95% of the sensor maximum is provisional. The entire group is provisional if its mask is wholly in an outer horizontal third and reaches the outer 5%. Prefer trusted points. On an answered frame, prune every provisional group with any point in the horizontal FOV and within half the maximum range, **including groups just inserted**. Trusted replacements survive. The first observation initializes a new floor without adding an object. |
| Approach | Same file `:127–150`: walk to the nearest XY point, retaining the previous goal for shifts <0.1 m or for shifts <0.5 m when the new point is >2 m away. The terminal range is independent of this goal: XY range of the closest point in XYZ (`map_controller.py:845–866`). |
| Verification | `map_controller.py:540–562,771–776`: on a fresh target detection during approach, check the last view's match to `Seems like there is a <target> ahead.` (`/` between target aliases). Retry on later sightings until ≥0.15, then latch. Here a single unmarked RGB image goes to the frontier VLM; its JSON score is **not a calibrated BLIP-2 cosine**. |
| STOP / release | `ascent_policy.py:888–939`: a latched approach stops at ≤0.60 m, or below 1.0 m when the change from the previous near range is <0.10 m. No final-frame box is required. Unverified arrival or approach timeout disables **all currently marked** 5 cm XY cells on that floor, clears its clouds and hands that action back to exploration. There is no radius ban. |

Two deliberate boundary choices: Step 3.5 requests the **1 m first-sighting gate** (VLFM rejects <1 m;
ASCENT itself rejects all cloud updates at ≤0.5 m). The preset applies the 1 m gate to new footprints and
the 0.5 m gate to refinements. It enforces **100 approach decisions** even in the sub-metre band, where
upstream's early forward return can bypass the timeout. Clipped/invalid Habitat depth and unanswered service
frames are not treated as measured evidence. ASCENT's floor exploration and learned PointNav are not ported.

### Paired office selection

The frozen cohort is `mp3d/sets/gt_yolo_val50.json`, **not** the first 50 episodes. From the repository root, `scripts/run_gt_yolo_scene.sh --prepare-only --scene-id 2azQ1b91cZZ --seed 17 --episodes 50 --output <input-dir>` validates all ordered starts, rotations, targets and reachability without running the GT/YOLO comparison. Pass its 50 IDs as separate `--episode-ids` arguments to each `mp3d/run_benchmark.sh --preset … --scene 2azQ1b91cZZ` invocation. `--episode-ids-file` is campaign-only and expects a plain JSON list, not the cohort object. Use separate output directories and one arm at a time.
