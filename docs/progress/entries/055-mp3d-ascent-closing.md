# 055 — MP3D ASCENT perception and closing

**Branch:** `feat/gt-yolo-comparison-nadav`  
**Status:** done  
**Roadmap:** [MP3D baseline comparison](../ROADMAP.md#done)

## Goal
Make the target-closing pipeline selectable on the same starts and exploration policy as PIGEON. Do not compare benchmark performance in this step.

## Steps
- [x] Audit the stale handoff against the checkout and pin the authors' ASCENT and VLFM revisions.
- [x] Run full-caption detection and MobileSAM, maintain the floor's target cloud, and share the frontier VLM for the approach check.
- [x] Exercise acceptance, rejection, timeout, same-frame search handoff and preset isolation with tests.
- [x] Smoke-test one real MP3D episode on the existing `qwen2.5vl:3b` service.

## Result
`2azQ1b91cZZ/000077` (chair): successful geometric STOP after 25 actions, 0.587 m cloud range, one image-text check. The checked-in [preset documentation](../../../sparx_agency/tasks/planning/objnav_benchmark_runtime/presets/README.md#source-and-parity) distinguishes the shared-model score and first-sighting rule from upstream. The 50 paired starts are reserved for the office.
