# 056 — MP3D preset audit before paired evaluation

**Branch:** `feat/gt-yolo-comparison-nadav`  
**Status:** done (pre-benchmark audit; office campaign not run)  
**Roadmap:** [MP3D comparison](../ROADMAP.md)

## Goal
Verify the two perception/closing integrations on household ObjectNav without changing the frontier policy or running the office cohort.

## Steps
- [x] Check prior artifacts and recover the pinned PIGEON source. Use both papers, both releases, pinned VLFM and Step 3.5 in lieu of the missing original spec.
- [x] Check effective constants, routing, service ownership and handoff; fix and regression-test discrepancies.
- [x] Run the test suites and both real Habitat smokes. Separate observed behavior from synthetic coverage.
- [x] Record the evidence, remaining limitations and exact paired commands in the requested audit report.

## Result
Both presets stopped successfully at the chair on `2azQ1b91cZZ/000077` (26 PIGEON actions, 25 ASCENT). On the frozen table start `000063`, PIGEON released to a frontier before stopping at 89 actions; ASCENT stopped at 112 using its near-range stall rule. Neither table STOP satisfied the evaluator. An earlier instrumented ASCENT trace instead rejected two arrivals, returned to scored frontiers and reached the action limit. Both arms used the same `qwen2.5vl:3b` service and 8192-token context. An additional cabinet start exercised the host's stair safety halt, not a target STOP.

130 focused tests passed. The full package run had the same 125 failures and 15 errors as the unmodified pre-audit commit. Both arms preflighted the exact ordered 50 starts without executing the campaign. See the [tracked preset contract](../../../sparx_agency/tasks/planning/objnav_benchmark_runtime/presets/README.md) and the workstation report `/tmp/sota_pipeline/audit_report.md` for source comparisons, test scope and office commands.
