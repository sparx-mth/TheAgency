# 062 - MP3D ASCENT pruning comparison

**Former branch:** `results/mp3d-ascent-cognav-micro-frontier-ab-4390`
**Status:** closed incomplete (2026-12-16)
**Roadmap item:** [Full paired validation](../ROADMAP.md)

## Goal
Compare only micro-frontier pruning on all 2,195 matched starts with live perception.

## Why
Test SPL improvement while protecting success and incorrect STOP counts.

## Steps
- [x] Fetch bb28611d and validate the official split.
- [x] Verify native models and both non-scoring service preflights; test isolated recovery, transition and publication.
- [x] Freeze the instrumented source and run under persistent supervision.
- [ ] Validate both arms, paired statistics and diagnostic archives.
- [ ] Publish compact evidence and verify remote revision.

## Closure
Pruning OFF completed all 2,195 starts. Pruning ON stopped after 228 non-error
executions and one map-exhaustion error on `2azQ1b91cZZ/000131`. The paired
comparison was not completed or published. Do not use it to change defaults.

## Notes
2026-12-15: User systemd has lingering enabled. Store raw video-free logs locally.

All 2,195 starts reachable; 2,191 within 1 mm of the published geodesic. The largest
absolute difference was 0.08157 m. All 112 shard selections passed the existing gate.
Both preflights returned identical methods after removing only the micro-frontier flag.
The named preset's default segmenter uses the MobileSAM weights via Ultralytics. This
experiment opts in to the native MobileSAM TinyViT loader (34bbbfd) for both arms,
retaining the MP3D wire and box contract. Native D-FINE-X and Swin-T OGC use their
original verified releases. All three services and rendering are on GPU 0; the
frontier/verification VLM is Qwen3-VL 8B Instruct, context 8192, seed 17, temperature 0.

The user service `mp3d-pruning-4390.service` is stopped and disabled. Keep
`BLOCKED.md`, `status.json`, checkpoints and traces in the original archive at
`~/GIT/mp3d-pruning-4390/runs/mp3d_val_ascent_cognav_pruning_4090/`.
Do not restart this campaign or mix its scores with a later run.

Step logs are sealed as lossless `steps.jsonl.gz` with a hash and trace summary.
Model-output and ordinary navigation failures are observations, not retry candidates.
Reproduction, statistical summaries, paired outcome audit and compact CSV/JSON are
published only after all records validate and a second analysis matches exactly.

2026-12-15: Initial revision `60955473`; 44 committed OFF records were saved
before an uncommitted stair-spawn diagnostic interrupted one shard. All 44 journal
rows and 12,471 decisions were checked, with zero paused steps. Preserve the original
manifest and worker receipts. The recovery path requires the exact recorder blob,
every other application byte unchanged, the six saved worker configurations and
journal-prefix hashes, and explicit source provenance on resumption. See the
[recording lesson](../../../LESSONS.md). No scoring, navigation or detector setting
was changed; the irreversible publication gate remains 2,195 validated pairs.

## Follow-up
First narrow the detector-based MP3D performance gap to ASCENT. Revisit pruning
only as a new experiment on a new branch, with a fresh output directory and both
arms run from the same improved baseline.

