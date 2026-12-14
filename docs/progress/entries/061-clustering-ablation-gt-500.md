# 061 - Ground-truth 500-episode frontier clustering ablation

**Branch:** `exp/clustering-ablation-gt-500`
**Status:** in-progress
**Roadmap item:** [GT clustering ablation](../ROADMAP.md#now)

## Goal
Run baseline and all seven frontier clustering blocks with ground-truth perception
on the exact 500 locked MP3D episodes used by [entry 060](060-clustering-ablation-500.md).
Save 4,000 real variant/episode records and a verified final comparison in
`runs/clustering_ablation_7blocks_gt`, without modifying the detector campaign.

## Why
The completed detector campaign used YOLO-World (`yolov8x-worldv2.pt`, confidence
0.05), not GT. This follow-up measures the clustering variants under ideal
simulator perception while retaining the same frontier VLM and episode selection.

## Steps
- [x] Verify detector-run provenance, available compute, and separate GT output.
- [x] Launch the real eight-variant GT campaign on the existing locked manifest.
- [x] Verify actual GT worker metadata, matching shared configuration, and saved real episodes.
- [x] Test and attach GT-aware persistent monitoring and checkpoint recovery.
- [x] Finish calibration and verify sustained parallel-worker progress.
- [ ] Complete 500 unique real episodes for each of the eight variants.
- [ ] Validate and reproduce the final report from the complete checkpoints.
- [ ] Archive the outcome and update the changelog/roadmap.

## Open questions
- Full campaign duration remains to be measured; calibration selected four workers.

## Notes
- 2026-12-13: Started the existing shell launcher with `--perception ground-truth`,
  `--output runs/clustering_ablation_7blocks_gt`, and the detector run's
  `locked_500_episodes.json` as `--manifest`. All eight variants are selected by
  default; no dry-run flag, reduced episode count, or policy changes were used.
- The VLM remains Qwen2.5-VL 7B (temperature 0, context 4096, reply cap 32,
  batch 256, LLM seed 0); the navigation seed remains 17, the action limit 500,
  and start validation stays enabled. Shared-config locks differ from entry 060
  only in `perception`. GT's existing instance-mask path replaces detector boxes
  and box-based depth: this is not a learned detector or a publishable
  standard-input result.
- Worker `run.json` confirms `ground_truth` detector backend, simulator device,
  `ground_truth_semantics: true`, segmentation enabled, `min_pixels: 64`, and
  `on_object_m: 0.25`; `publishable` is false. Ollama is still required for
  frontier scoring; no detector HTTP service is needed or started.
- The completed detector directory is untouched. GT runtime artifacts include
  `launch.json` (exact command and nonsecret environment pins), `launcher.log`,
  per-variant episode checkpoints, and local `monitor.py`/`supervise.py` helpers.
  The GT monitor checks the original manifest and all eight configuration locks,
  real-run flags, unique episode keys, errors, disk space, and run-scoped workers.
- The supervisor checks every minute, preserves GT/output/manifest arguments and
  environment on restart, and checks only the VLM service (not the absent
  detector). Worker/launcher failures, stale heartbeats/steps, or 30 minutes
  without checkpoint progress trigger bounded recovery. Integrity errors or
  five retries without progress stop with an explicit blocked status. Mocked
  tests cover unsafe perception/output refusal, exact restart arguments and
  environment, process ownership/PID reuse, completion, and integrity refusal.
- 2026-12-13 13:47 UTC: Three real baseline episodes were saved with no agent
  errors during calibration. Launcher PID 599743 and detached supervisor PID
  600919 were alive. Live status is
  `runs/clustering_ablation_7blocks_gt/supervisor_status.json`; dated counts here
  are historical snapshots, not current completion claims.
- 2026-12-13 13:51 UTC: Calibration measured ~1,332 MiB VRAM / 2,048 MiB RSS
  per worker and selected four parallel workers. Verified 11 real baseline rows,
  healthy worker heartbeats, zero episode-level agent errors, and matching
  episode/configuration locks. All seven candidates remain queued after baseline.
  The tracked detector artifacts have no modifications; the GT final report does
  not yet exist.

## Result
Pending. This is a real GT run, not a dry run; completion and a final report are
not claimed until all 4,000 records have been verified.
