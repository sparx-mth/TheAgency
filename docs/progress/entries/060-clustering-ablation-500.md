# 060 - Full 500-episode frontier clustering ablation

**Branch:** `exp/clustering-ablation-500`
**Status:** done
**Roadmap item:** [Full clustering ablation](../ROADMAP.md#done)

## Goal
Run `./scripts/run_clustering_ablation.sh` until baseline and all seven candidate
blocks each contain the same 500 locked MP3D episodes, then verify the generated
`runs/clustering_ablation_7blocks/FINAL_COMPARISON_REPORT.md` against real checkpoints.

## Why
The clustering implementations need a paired full-benchmark comparison, not
synthetic dry-run metrics or an incomplete sample.

## Steps
- [x] Inspect runner/resume behavior, available GPU, datasets, model assets, and environments.
- [x] Launch the requested script with persistent console logging.
- [x] Repair isolated-environment dependencies and ROS Python-path contamination; validate 35 regression tests.
- [x] Prevent calibration selection collisions on resume; validate all 37 isolation/launcher/resume tests.
- [x] Attach a tested persistent supervisor for checkpoint-preserving transient recovery.
- [x] Diagnose and fix launch/runtime failures without changing benchmark semantics.
- [x] Monitor all eight variants to 500 real episodes each, resuming after interruptions.
- [x] Validate unique episode keys, manifest/config locks, error records, and final report completeness.
- [x] Record the outcome and any nontrivial recovery lessons.

## Open questions
- None for execution. Candidate improvements remain statistically inconclusive on this 500-episode sample.

## Notes
- 2026-12-10: Started on `pcn87652` (RTX 4090, 24 GiB VRAM, 62 GiB host RAM).
  Habitat, detector, MP3D scenes, YOLO-World/CLIP weights, and Qwen2.5-VL 7B assets
  are present locally. Initial free disk space was 146 GiB.
- 2026-12-10: Launcher is provisioning `.venv_ablation`. Persistent output is
  `runs/clustering_ablation_7blocks/launcher.log`. Defaults are preserved:
  detector-service perception, Qwen2.5-VL 7B, seed 17, validated starts, 500-step limit.
- 2026-12-10: Initial launch failed on missing PyYAML. Fixed the full eager CPU
  import chain and cleared inherited ROS Python paths; restarted the same script.
  Both isolation and launcher suites pass in `.venv_ablation` (35 tests).
- 2026-12-10: The five-episode calibration selected three workers (~1,110 MiB VRAM
  per worker). At 10:28 UTC, baseline had 21/500 durable real episodes, the other
  seven variants had not started, and no episode reported an agent error.
  `monitor.py`, `monitor_status.json`, and `monitor_history.jsonl` under the run
  directory validate manifest/config locks, unique keys, real-run flags, live
  worker heartbeats, and disk space without changing benchmark records.
- 2026-12-10: Investigated occasional malformed VLM JSON replies. The service had
  1,702 HTTP 200 responses and no HTTP errors at inspection; completed episodes
  contain valid frontier calls/scores. Existing nearest-frontier fallback remains
  unchanged. These model-output failures must not be hidden or confused with a
  dead service. The foreground terminal wait is capped at five minutes; the
  benchmark itself runs in a persistent background terminal.
- 2026-12-10: Resume audit found calibration reusing a fixed directory after its
  episode selection changes. Fixed with scene/selection-specific directory names;
  tests reproduce interruptions after one and five committed calibration episodes.
  No navigation, perception, scoring, or benchmark configuration was changed.
- 2026-12-10: `runs/clustering_ablation_7blocks/supervise.py` is attached to the
  current launcher. It checks every minute, retries the same shell script after
  worker/launcher crashes, 30-minute worker stalls, or three failed service-health
  checks, and retains all checkpoints. Process cleanup checks PID start times and
  only touches the attached launcher's descendants. Integrity errors and five
  restarts without episode progress stop with an explicit blocked status rather
  than silently producing a success report. Process ownership, PID reuse,
  completion, integrity refusal, and restart paths were tested with mocks.
  Current status/history: `supervisor_status.json`, `supervisor_history.jsonl`,
  and `supervisor.console.log` under the run directory.
- 2026-12-10 10:45 UTC: 47/4,000 variant/episode records saved (baseline 47/500;
  all seven candidates pending), no episode-level agent errors. The final report
  does not yet exist. Dependency CVE checks found no known issues for the four
  newly added direct dependencies at their installed versions.
- 2026-12-10 10:57–11:04 UTC: Verified real crash recovery with one controlled,
  process-tree-scoped restart. The supervisor relaunched the exact shell command
  at 10:58 UTC, retained all 62 committed records, completed the remaining
  first-scene calibration episode in its corrected directory, and continued with
  three workers. At 11:04 UTC there were 78/4,000 unique real records (1.95%),
  all in baseline, with no episode-level agent errors. Supervisor PID 274515 and
  current launcher PID 280001 were alive. Read `supervisor_status.json` for later
  progress rather than treating this dated snapshot as current.
- 2026-12-11 22:39 UTC: The persistent supervisor recorded `complete_verified`:
  all eight variants completed 500 episodes and the final comparison was generated.
- 2026-12-13: Independently revalidated all 4,000 rows: exactly 500 unique locked
  episode identities per variant, every `dry_run` flag false, zero episode-level
  agent errors, and all eight configuration locks matching. Recomputed statistics
  and report exactly match the saved artifacts. The supervisor and workers exited.

## Result
Completed the real 8 × 500 MP3D campaign with detector-service perception and
Qwen2.5-VL 7B. The [final report](../../../runs/clustering_ablation_7blocks/FINAL_COMPARISON_REPORT.md),
machine-readable summary, locked manifest, all eight episode checkpoints/config
locks, runtime calibration, and verified completion status are archived in Git.
Worker/service logs and local supervision scripts remain local run artifacts.

Baseline SR/SPL: 22.40% / 9.06%. `opening_view` has the highest SR (25.00%);
`cognav_cc` has the highest SPL (9.83%). No candidate has a statistically
significant improvement over baseline at α=0.05. Keep baseline as the default.
Zero episode-level agent errors does not imply zero handled VLM-output failures;
the existing fallback behavior noted above was preserved.

See the 2026-12-13 completion entry in [CHANGELOG.md](../../../CHANGELOG.md) and
the 2026-12-10 startup/calibration recovery entries in [LESSONS.md](../../../LESSONS.md).
