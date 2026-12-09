# 058 — MP3D ASCENT instance closing

**Goal:** convert detector evidence into an approach to the same household object. No training, hardware changes, stair-policy changes or evaluator changes.

- [x] Test strict picture decoding and a selective same-view retry against distractors. Archived native proposal `oLBMNvg9in8/000120`, step 1, now passes the decoder; this is a fixed-box test, **not** a recovered episode.
- [x] Associate mask clouds, verification views and terminal geometry per candidate; expire stale points and recheck a newer terminal view.
- [x] Test actual action attribution, depthless re-look, blocked/no-route release, reachable side views and diagnostic stages.
- [x] Prepare matched ASCENT/legacy starts, regression controls and shareable per-arm reports offline. Identical 24 IDs: 12 historical losses and 12 detector wins. Both the [pre-fix](../../../runs/mp3d_ascent_instance_study/reference-dev/episode_ids.json) and [corrected](../../../runs/mp3d_ascent_instance_study/fixed-dev/episode_ids.json) pairs are prepared, not run.
- [ ] When resources are free: run controlled starts first, inspect newly lost successes and false claims, then consider full validation. Do not mix the ongoing native weights-only replay with a policy change.

**Historical reference only:** original converted-detector losses intersected with Ideal-GT wins, 698/698 failures by selection; SR 0, SPL 0, 280 out-of-zone target STOPs, 238,276 actions (341.37/episode). The six safety halts are not target STOPs. [Original failed IDs](../../../runs/mp3d_ascent_loss698/cohort/failed_698_ids.txt) (workstation artifact). No new episode outcome can be inferred from a code edit or a synthetic test.

**Already-running native weights only, not entry 058:** [snapshot](../../../runs/mp3d_ascent_instance_study/weights-only-snapshot/summary.json), 2026-12-09 12:51 UTC. 120 scored; 10 gained − 0 lost = +10 on those paired original losses; 110 [still failed](../../../runs/mp3d_ascent_instance_study/weights-only-snapshot/still_failed_698_ids.txt), 578 pending, no agent errors. On these same 120: old SR/SPL 0/0, 64 wrong target STOPs, 285.12 mean steps; native SR .0833, SPL .02519, 58 wrong target STOPs, 279.83 mean steps. Neither is full-validation performance. The corrected policy has **no scored starts**.

**Validation:** 119 targeted CPU tests passed (including neighboring closing/STOP tests); 37 additional isolation checks passed. One pre-existing static audit, `test_no_computed_import_in_core_escapes_the_scan`, flags the native loader's dynamic import in `ascent_releases.py`; the identical failure was reproduced read-only on `cbed01f9`. No guard was weakened. No Habitat, rendering, model inference, retraining or evaluation campaign started. [Run and reporting instructions](../../../sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/ASCENT_PAIR.md).

