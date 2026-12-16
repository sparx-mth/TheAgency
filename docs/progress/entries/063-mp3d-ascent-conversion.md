# 063 — MP3D ASCENT: convert evidence into efficient successes

**Branch:** `exp/mp3d-ascent-conversion`  
**Status:** in progress  
**Roadmap item:** [Joint SR/SPL](../ROADMAP.md#now)

## Goal
Improve both metrics on MP3D v1 (878 / 922 / 977 successes; reference requires
≥977 **and** ≥15.50% SPL). Preserve official starts, sensors, agent navmesh,
actions, 500-action limit and scoring. Never run the discontinued pruning arm.

## Why
`23798488` OFF (including the documented recorder transition) is the measured
control. `a4dca7d2` differs only in progress notes. A detection, veto, avoided
timeout or counterfactual is not an additional successful episode.

## Steps
- [x] Verify primary journals, episode identity and pre-action STOP estimate.
- [x] Test and dispatch a distinct budget STOP, including spawn and safety precedence.
- [x] Separate negative evidence from fresh permission; bound relooks and switched pursuit.
- [x] Check candidate, mask, verifier and terminal-point ownership, including recent views.
- [ ] Validate detector counters, vocabulary and routing with positive and negative views.
- [ ] Check observed depth, occlusion, association, expiry and reachable approaches.
- [ ] Separate MobileSAM implementation from frontier partition on fixed starts.
- [ ] Diagnose remaining observed-map navigation losses and test evidenced repairs.
- [ ] Compare frozen candidates; report paired gains/losses, category, scene and cost.

## Open questions
How much survives closed-loop execution? Use training scenes for tuning, selected
regressions **and wins** for checks, not for an estimate of full validation SR.
Reject regressions in either metric or keep the treatment isolated. Reserve full
validation for a frozen configuration. No annotation or scoring inputs to policy.

## Notes
- 2026-12-16: Primary `off/<scene>/shard_*/episodes.jsonl` only (112 shards),
  keyed by scene/content index: 819/2,195, **37.3121% / 14.6080%**; 816 limits,
  540 failed target STOPs. Offline only: substitute STOP at trajectory row 499
  using that row's path, strict distance <0.1, not the action-500 endpoint:
  +65 (44 seating, 43 in pLe4wQe7qrG), **40.2733% / 14.8046%** hypothetical.
  Independent outputs under `runs/mp3d_conversion_063/`. No historical writes.
- 2026-12-16: Four new tests reproduced final turns / verification instead of STOP.
  ASCENT now uses the policy's last-slot dispatch, distinct `LAST_STEP` phase;
  no scoring changes. 78 focused tests passed, including a full 500-decision
  agent/converter loop, active approach, spawn recovery and earlier safety halt.
- 2026-12-16: `stop-smoke` (`8c411d2d`, 418 s, 3,272 actions) vs OFF, 12 **selected**
  starts: 6→8, +2/−0, SR 50→66.67%, SPL 24.6742→25.8916%. Only pLe4wQe7qrG/144
  (seating) was gained on action 500. 2azQ1b91cZZ/60 (table) diverged **before**
  the treatment (STOP 339); QUCTc6BB5sX/86 (table) did not convert. Five real
  budget STOPs. Retain the rule; do not infer a deterministic 65 gains.
- 2026-12-16: No recorded timeout despite 35 non-target endings with ≥100 closing
  actions; 19 wins also used ≥100. Six failing regressions now pass: preserve
  negative votes and checked capture across releases, rearm retired hypotheses
  only on admissible displaced evidence, one relook per 0.5 m, yield after 16
  stationary or 100 pursuit actions across switches (16 non-pursuit steps to
  restore budget). Terminal arrival still allowed. 93 tests passed. Next: paired smoke.
- 2026-12-16: `state-smoke` (`416b664f`, 437 s), 9/12, **75% / 30.6330%**, 2,565
  actions, 552 vs 717 VLM calls. +Z6MFQCViBuw/68 (chair, 487→3 relooks, success
  94), +QUCTc6BB5sX/86 (table), −pLe4wQe7qrG/144 (seating). The last two
  diverged at frontiers 38 and 27, not a demonstrated closing effect. X7HyMhZNoso/96
  moved 62 m but still failed (219 negative replies). 2azQ1b91cZZ/23 dropped
  from 427 to 5 relooks but now stopped at a wrong cabinet. Keep both failures.
- 2026-12-16: Offline `off-audit.json`: 516/540 failed target points >0.5 m
  outside eligible OBBs, but only 8 outside their own box; also 12 such wins.
  Scores 0.98/1.00 in both populations. 583 wins used stored views and 500 used
  a different frame for range vs verification. No threshold or fresh-box veto.
  Six new red→green tests: intersect mask with prompt, attenuate background only
  in the crop, track both point sources, check old surfaces against last capture,
  never steer to pruned data. Pending controlled train result, not promoted.

## Result
Pending. Track the best fully measured run separately from every subset.
