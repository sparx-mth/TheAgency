# 065 - CSV-guided MP3D comparisons

**Branch:** `exp/mp3d-ascent-csv5`
**Status:** in-progress
**Roadmap item:** [Matched decisions](../ROADMAP.md#now)

## Goal
Show five distinct MP3D val starts from the 698 with a measured upstream win and a current loss. Reuse exactly one pre-existing upstream win. No pruning-ON.

## Why
The sheet is a shortlist, not a local trial. Its YOLO column is not current RPT. This targeted sample is for diagnosis, not a success rate estimate.

## Steps
- [x] Check hardware, source, historical artifacts and the CSV against MP3D content indices.
- [ ] Verify four new single-start ASCENT wins with original checkpoints and all services.
- [ ] Measure the latest policy on identical starts and replace ties from new scenes if necessary.
- [ ] Align pre-action observations, explain misses from both logs and decode-check the exports.

## Open questions
- Do all CSV wins reproduce? A timeout or transport fallback is not a valid result.

## Notes
- 2026-12-16: One prior upstream win, QUCTc6BB5sX/000053, is outside the CSV but inside the cohort. Restrict all new reference runs to CSV wins. Use the original worktree read-only; keep run-specific data outside this branch.

## Result
Pending verification.
