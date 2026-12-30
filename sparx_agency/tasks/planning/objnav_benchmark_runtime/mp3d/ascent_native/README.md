# Native ASCENT targets in MP3D ObjectNav

The default MP3D visual `rpt` preset **executes** the released actor. It is not the full ASCENT exploration policy. Our frontier images, scorer, clustering and RPT* still select exploration actions. A matched target trace is stronger evidence than equal success rates, but does not establish equivalence on unobserved inputs.

The native actor owns detector routing, MobileSAM, filtered-depth goal clouds, BLIP-2 verification, initialization, target alignment, PointNav, rejection and target/budget STOP. A missing detection is not a command to forget a goal. When the actor calls `_explore`, RPT takes the same decision unless the release's history or final-step override wins. Purely exploratory stair moves and camera corrections also go to RPT; the actual emitted action updates history and pitch. The native maps still observe every frame. Neither the high-level ASCENT floor/region planner nor its Qwen2.5 exploration server is used. RPT's own exploration exhaustion and safety halts are not target STOPs.

One BLIP-2 checkpoint serves both roles. `/frontier_itc` scores the existing sheet of one to three marked frontier views against `Seems like there is a <target> ahead.` RPT* receives the similarity clipped to [0,1], not a calibrated probability. `/blip2itm` still receives the whole unmarked frame; only this call updates native verification state. No Qwen or Ollama server is needed. Restart any older native host and use a new output directory.

## Ground truth in place of the detectors

`--perception ground-truth --detector-backend ascent --policy-config ../presets/ascent.json` keeps this actor and simulator and replaces only its three perception clients (`ground_truth.py`): boxes score 1.0 under ASCENT's own class names, and masks are the instance's pixels. BLIP-2, RAM++, RedNet, PointNav, object memory, rejection and STOP stay the release's. A semantic sensor is added beside Lab's RGB-D with MP3D's published scene config; it does not change RGB, depth or the navmesh. The run is diagnostic, never publishable. Full split: [`scripts/run_gt_ascent_closing.py`](../../../../../../scripts/run_gt_ascent_closing.py).

## Provision once, outside this repository

1. Use a recursive checkout of [ASCENT at 8f7bbf90](https://github.com/Zeying-Gong/ascent/tree/8f7bbf906c84). Check out that revision, then update submodules recursively **at their gitlinks**, not the newest upstream branches. `ASCENT_ROOT` is its absolute root. Keep the checkout and its git metadata. Write access to `lockfiles/` there is required by the original clients.
2. In an isolated Python 3.9 environment follow the [release installation instructions](https://github.com/Zeying-Gong/ascent/blob/8f7bbf906c84/README.md). Use the linked Linux `habitat-sim=0.3.1` **py3.9 headless Bullet** package, build `3d6d67d6deae4ab2472cc84df7a3cef1503f606d`, and the pinned Lab and Baselines sources under `third_party/habitat-lab` (`14261677`). Install Torch 2.1.0, torchvision 0.16.0 and torchaudio 2.1.0 from the cu118 wheel index. Set `ASCENT_PY` to this interpreter for **both** the simulator worker and the model host. This is not the generic 0.2.4 environment or the detector-only venv.
3. Install [the runtime dependencies](requirements.txt) in that environment, install the two Lab packages from the checkout, then install `salesforce-lavis==1.0.2` with `--no-deps`. The LAVIS wheel asks for Transformers <4.27 and headless OpenCV 4.5.5; ASCENT explicitly specifies Transformers 4.37.0 **after** LAVIS and `opencv-python==4.10.0.84`. Do not let a second OpenCV wheel replace the imported module. Compile `groundingdino._C` in place from the pinned `third_party/GroundingDINO` with the matching CUDA toolkit. Do not edit the gitlinks or install a different VLFM/MobileSAM ahead of them. The package loader checks source locations.
4. Install the [release weights](https://github.com/Zeying-Gong/ascent/blob/8f7bbf906c84/README.md#weight_lifting-downloading-model-weights) under `ASCENT_ROOT/pretrained_weights`: `dfine_x_obj2coco.pth`, `groundingdino_swint_ogc.pth`, `mobile_sam.pt`, `ram_plus_swin_large_14m.pth`, `rednet_semmap_mp3d_40.pth`, `resnet50_places365.pth.tar`. VLFM supplies `third_party/vlfm/data/pointnav_weights.pth`. Use the pinned `google-bert/bert-base-uncased` directory at the **root** of ASCENT. [Detector provisioning](../../../../mapping/scene_graph/serve/README.md#ascents-mp3d-detector-pair) supplies the detector files and BERT bundle; symlinks to verified weights are fine. It does not supply the entire runtime.
5. Cache [BLIP-2 pretrain](https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained.pth) and [EVA ViT-G](https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/eva_vit_g.pth) as `blip2_pretrained.pth` and `eva_vit_g.pth` in Torch Hub's `checkpoints/` (`$TORCH_HOME/hub/checkpoints` if set). The local SHA-256 locks in `reference.py` and `core/mapping/detection/ascent_releases.py` are measurements of these assets, not a claim to have the authors' original machine. Model inference must work offline. No Qwen2.5 exploration weights are required.
6. Install licensed MP3D scenes and the published ObjectNav v1 episodes as in [the MP3D guide](../README.md). Set `MP3D_EPISODES_DIR` to the directory containing `val.json.gz` and `content/`, and `MP3D_SCENES_DIR` to the parent of `mp3d/`. Chat model settings are ignored.

The default `ASCENT_VALIDATION_PROFILE=release` rejects the wrong Torch wheels. The explicit `sm120` diagnostic profile accepts only the local alternative Torch 2.8.0 / torchvision 0.23.0 / audio 2.8.0 cu128, runs RAM++ on CPU and is **not publishable**. It needs a compatible DINO extension and, for the verified original checkpoints, `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`. It is not a fallback. Do not load untrusted checkpoints. Never launch a second GPU worker on a card without headroom.

## Run and compare

From the repository root, on compatible idle hardware with the variables above set:

```bash
runtime=sparx_agency/tasks/planning/objnav_benchmark_runtime
native=sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MP3D_ACTION_TRACE=1
bash "$runtime/mp3d/run_benchmark.sh" --preset ascent --scene 8194nk5LbLH \
  --episode-ids 8194nk5LbLH/000113 8194nk5LbLH/000135 8194nk5LbLH/000164 \
  --record-log-only --full-records --output runs/native-targets
```

The launcher starts `ascent_native.serve` or checks a running host on `DETECTOR_PORT` (default 18093). It will not start a second SAM, scope the detector vocabulary, or install models. The existing GPU planner's vision slot (`YOLO_VRAM_MIB`) now accounts for the whole host; each worker additionally needs EGL, RedNet, Places365 and PointNav. `GPU_PLAN=off` requires an already running native service. Use a fresh output directory. The legacy ablation uses the same service with `--preset ascent-legacy-closing`.

For a comparison, keep a dedicated serial host running in a separate terminal with `"$ASCENT_PY" -m "$native.serve" --audit-inputs` (also works before the live run). The audit option adds a response header containing hashes of the actual decoded array and model inputs, never an image. **Only** on a device with enough free memory for host and worker, acknowledge the shared device via `--allow-shared-gpu`. Alternatively put the loopback host on a second GPU with `CUDA_VISIBLE_DEVICES`. Run one worker at a time:

```bash
"$ASCENT_PY" -m "$native.replay" --run runs/native-targets --output runs/native-targets-pair --allow-shared-gpu
"$ASCENT_PY" -m "$native.replay" --timeline runs/chair_8194nk5LbLH_000113_20261220/timeline.csv \
  --output runs/native-chair-pair --allow-shared-gpu
ASCENT_NATIVE_TESTS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$ASCENT_PY" -m pytest \
  "$runtime/tests/test_ascent_native_reference.py"
```

`--run` reads one complete single-scene worker in original episode order. For an interrupted, never-resumed worker, `--committed-prefix N` requires exactly N scored rows, in order from the first start, with every step present. It excludes unfinished recordings. Don't concatenate independent actor lifetimes: the random stream persists across episode resets. `--timeline` renders the published scene content index 113, not the internal legacy ID. It compares fresh adapter and direct-actor executions while driving the simulator with the archived actions. It reports any discrepancy with those recorded actions separately. Do not count a forced trajectory as a navigation success. `comparison.json` lists mismatches per field and step; full paired JSON files retain the values. Missing model evidence, missing active simulator receipts, and mismatches are not passes.

`oracle.py` constructs an independent Lab environment and an original `Ascent_Policy` (not `NativePipeline`). The supplied decisions are recorded search actions at `_explore` and for non-target camera/stair movement. The latter's discarded native action is compared separately as `exploration_proposal`. Detections, masks, map updates, scores and target controller actions are recomputed. Both sides log actual reads of `_blip_cosine`, not just every frame's new value. Both paths use a **shared** model host, original clients, and common hash helpers. This catches adapter/ordering mistakes, not a common dependency error or a different result on an independently provisioned server. No claim is made about the published planner's path or PointNav history acquired in its own `_explore`.

See the [stage contract](../../presets/README.md#source-and-parity) and [validation report](./VALIDATION.md). The project-side detector service `--backend ascent` remains a detector-only probe; it cannot serve an ASCENT episode.
