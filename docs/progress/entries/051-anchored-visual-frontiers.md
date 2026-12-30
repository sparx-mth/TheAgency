# 051 — Anchored visual frontiers

**Branch:** `feat/objnav-vlm-frontiers-nadav` · **Roadmap:** [Next](../ROADMAP.md#next)

- [x] Keep an immutable birth edge and retire it on arrival or measured discovery, independently of scoring.
- [x] Update weak scores only on distinct, better evidence; re-solve when a probability changes.
- [x] Exercise the lifecycle, selector, routing, service failures, floor isolation and replay on CPU.
- [x] Pair baseline (`3b3e315a`), anchors only, and anchors + upgrades on 64 fixed MP3D starts; compare SR/SPL, drift, upgrades, query cost and evaluator-only direction alignment.
- [x] Test two isolated refinements (evidence gain .08; RPT* probability floor .10) closed-loop on the same starts. Neither beats baseline on both metrics; keep both opt-in.

Keep the visual method free of room priors. Use the same real frontier model, detector mode, seed, simulator and scoring protocol across arms. Keep incomplete runs distinct from completed paired results.

Final run root: `runs/mp3d_anchor_paired64_final_20261130/`. Model `qwen2.5vl:7b`, pinned private Ollama 0.40.18, seed 17, GT target/stair perception and masks. Candidates were drawn before outcomes (d0 ≥3 m, eight flat-house scenes, one draw per scene-specific geodesic octile). Baseline is an untouched detached checkout; the run manifest hashes the candidate source files. No cached answer replay.

Pilot `runs/mp3d_anchor_paired64_20261130/`: reused its **complete unchanged baseline only**, after checking all 64 IDs and the manifest. Its partial anchor arm was stopped and excluded: static multipart and long-flank tests required an association/discovery correction. Both scored candidate arms use the same corrected snapshot.

**Result:** [report, portable metrics and all 320 paired rows](../../../sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/results/mp3d_anchor_paired64_20261130/summary.md). Final route-weight trial and combined report: `runs/mp3d_anchor_paired64_routefloor_20261130/`. Available regression suites: 1,751 passed, 3 skipped. Six additional HM3D campaign tests require the missing v2 validation fixture; verified the same failures on the untouched baseline. No staged or committed changes required to run the experiment.
