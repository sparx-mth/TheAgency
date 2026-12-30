# 053 – Soft visual frontier commitment

**Branch:** `fix/soft-frontier-commitment`  
**Status:** done (cohort-dependent results; no significant pooled SR/SPL difference)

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

## Disjoint replication (predeclared before the new runs)

- [x] Select the next eight qualifying MP3D v1 val episodes in each original house by the frozen historical failure/difficulty/ID ranking. Exclude both the original 64 and the earlier tuning IDs. Require the same navmesh, floor, distance and historical branching gates. Use the underlying historical survey where the capped hard-400 list is too short; never use the evaluated arms' outcomes for selection.
- [x] Run only the 192 new policy/episode combinations, using the original three Python fingerprints, Qwen3-VL 8B digest, Ideal GT masks/boxes, seed 17, 500-action budget, observer and GPU admission protocol.
- [x] Verify all 384 policy rows. Report the new 64 separately, then pool per-episode observations for the full 128. For each of the three policy contrasts, test SR by two-sided exact McNemar and mean SPL by a two-sided paired sign-flip test (100,000 draws, fixed seed key). Apply Holm's correction across these six primary tests at 0.05. Keep errors as failures; do not make replacement draws or tune on the new outcomes.

[Replication and pooled report](../../../sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/results/mp3d_soft_commitment_hard128_qwen3vl8b_ideal_gt/comparison.md). Verified zero shared scene/start positions. Of the 64 new IDs, 58 were in the capped hard-400 list; six more from its underlying verified survey kept the original house quotas. Current admission: five parallel workers, two inference slots. No new agent errors or VLM failures. Soft gained ten and lost six successes against rigid on these new starts, reversing the original three gains and seven losses. Pooled: baseline 61/128, rigid and soft each 60/128; all six Holm-adjusted primary p-values are 1.0. This does not establish equivalence.

## Easy-128 (predeclared before rollout)

- [x] In each of the same eight MP3D v1 val houses, select the 16 shortest finite agent-navmesh geodesics to a goal viewpoint (ties: episode ID). Require a navigable floor start outside the 0.10 m success radius, the same goal storey, a path remaining within 0.20 m of spawn elevation, and agreement with the published distance to 1 mm. Exclude the prior hard-128 and earlier tuning IDs. Reject scene-local 3-D spawn separation ≤1 cm against **every** prior hard start and within the easy cohort, independent of heading/category. No policy outcomes or VLM answers are used to pick starts.
- [x] Run 384 fresh closed-loop rollouts into a separate root, with the three previously evaluated source fingerprints, same model digest, seed, GT inputs, action budget, passive audit and 4090 worker admission. Retain agent exceptions as failures; never replace a start.
- [x] Report easy-only metrics and two-sided paired SR (exact McNemar) and SPL (100,000 sign flips) tests, with Holm correction across the six primary tests at α=0.05 and pointwise within-house paired bootstrap intervals. With no significant advantage, prefer the contender with the fewest total VLM requests **and** fewest mid-route RPT* replans. If those minima disagree, report the trade-off rather than invent a weighting.

[Easy-128 report](../../../sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/results/mp3d_soft_commitment_easy128_qwen3vl8b_ideal_gt/comparison.md): 1.810 m median initial geodesic, zero overlapping native spawns (nearest hard start 0.2747 m). Baseline/rigid/soft solved 121/123/121. No primary contrast reached significance; rigid wins the efficiency tie-break with 773 VLM calls and 6 mid-route solves. All 384 rows were verified; no agent or VLM errors. Raw workers, server and supervisor logs remain under `runs/mp3d_soft_commitment_easy128_qwen3vl8b_ideal_gt/`.

