# 050 – Full MP3D GT frontier VLM comparison

**Branch:** `feat/objnav-vlm-frontiers-nadav`

**Status:** done

**Roadmap item:** [Full MP3D GT frontier VLM comparison](../ROADMAP.md#done)

## Goal
Compare Qwen3-VL 8B, Gemma 4 12B and Gemma 4 26B-A4B, in that order, with the archived Qwen2.5-VL 7B run. Each arm must cover the same 2,195 validation episodes, without YOLO, SAM services or VLM answer replay.

## Why
A newer policy on the same episodes would confound a comparison meant to vary only the frontier VLM. Ground-truth results are diagnostic upper bounds, not publishable benchmark scores.

## Steps
- [x] Identify the reference policy, its detailed recording profile and the three private model manifests.
- [x] Pin the execution source, check the image route and size the worker pool on the live GPU.
- [x] Launch and verify a detached, sequential run with persistent logs and guarded resume.
- [x] Verify full episode coverage per arm and compare the four sets of metrics.

## Notes
- 2026-11-26: `5781b697` contains the baseline's recorded workstation changes and its recording-wrapper fix, before the stair-spawn and bearing policy changes. Only the image-request transport/metadata from `7b068f51` is needed on top.
- 2026-11-26: GPU qualification on the RTX 4090: peak total card usage 7,867 / 8,679 / 16,479 MiB for 8B / 12B / 26B; admission 5 / 5 / 3 workers at 2 / 2 / 1 request slots. Measurements precede renderers; admission is measured again at each launch.
- 2026-11-26 16:57 UTC: started `mp3d-vlm-sequence-8b69076b63.service`. The first arm wrote scored episode rows and live image answers under `runs/mp3d_v1_val_gt_vlm_sequence/`. Its `comparison.md` is the source of verified full-split results; no new arm was complete at launch.

## Result
The sequence finished on 2026-11-28 at 08:04 UTC. All three arms exited successfully. Each scored the same 2,195 reference IDs and targets exactly once, with zero agent errors. The [four-model comparison](../../../sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/results/mp3d_v1_val_gt_vlm_sequence/comparison.md) includes the archived 7B row and the inference-runtime caveat.
