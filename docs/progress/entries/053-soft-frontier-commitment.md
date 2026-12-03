# 053 – Soft visual frontier commitment

**Branch:** `fix/soft-frontier-commitment`  
**Status:** done (measured regression)  
**Roadmap item:** [ObjectNav frontier commitment](../ROADMAP.md)

## Goal and rationale

Keep useful routes, not stale standing points. Fewer planner/model calls are secondary to finding the object efficiently.

## Steps

- [x] Release missing IDs; retain active, shifted IDs; verify early physical discovery at 1–2 m.
- [x] Restore progress/offset checks, admit bounded nearby challengers, and reserve STOP for target closing.
- [x] Run regression tests before the benchmark (926 passed: ObjectNav policy, benchmark contracts, motion observer, study and diagnostics).
- [x] Freeze and compare `5f4ffa3d`, `f8535f2b`, and the tested working tree on the 64 published starts with Ideal GT, seed 17 and the same Qwen3-VL 8B on all arms.

## Notes

- Keep crashes as failures, not replacements. Do not select thresholds per episode or compare the historical 3B numbers as if they were 8B controls.
- 2026-12-03: GPU study root `runs/mp3d_soft_commitment_hard64_qwen3vl8b_ideal_gt/`; all three arms share one measured private server.

## Result

[Verified table](../../../sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/results/mp3d_soft_commitment_hard64_qwen3vl8b_ideal_gt/comparison.md) · [64 paired starts and all terminations](../../../sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/results/mp3d_soft_commitment_hard64_qwen3vl8b_ideal_gt/episodes.csv). Six Habitat workers, two concurrent inference slots, no VLM failures. No trial was dropped.

- Against rigid, soft gained three successes and lost seven (six timeouts and one failed STOP); mean SPL fell by 0.0393. Against baseline it gained three and lost five. These are paired observations from one deliberately hard cohort, not a population ranking.
- Soft recorded 797 path releases for a missing frontier across 61 episodes, versus only 72 opportunistic solves and 66 accepted switches. The common mid-route metric can include missing-but-not-retired IDs; 808 mid-route solves do not imply 808 discretionary switches.
- None of the three arms exhausted the fallback to a hold. All 13 soft failed STOPs were in target closing. The same map-boundary error during closing was retained in rigid and soft. Final mean geodesic distance improved (7.04 / 6.50 / 5.96 m for baseline / rigid / soft), but not enough to deliver more valid STOPs.
- Do not promote the softened behavior as an SR/SPL improvement. A next ablation should keep immediate release of a vanished goal, but test taking a still-valid next target without a full solve, separately from changing target closing, on independent starts.

