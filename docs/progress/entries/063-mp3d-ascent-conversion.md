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
- [x] Validate detector counters, vocabulary and routing with positive and negative views.
- [x] Check observed depth, occlusion, association, expiry and reachable approaches.
- [x] Separate MobileSAM implementation from frontier partition on fixed starts.
- [x] Diagnose remaining observed-map navigation losses and test evidenced repairs.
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
  never steer to pruned data.

### 2026-12-16 · Live train controls, not validation

Same 20 starts, 17 scenes, two starts each for ten categories. Gains/losses are
versus the preceding row. Cost includes launch; calls are live VLM requests.

| arm | commit | wins | +/− | SR / SPL (%) | actions | calls | seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| stop-dev | 8c411d2d | 5 | — | 25 / 2.8760 | 7381 | 952 | 1147 |
| state-dev | 416b664f | 4 | 0/1 | 20 / 2.6221 | 7179 | 878 | 1185 |
| grounded-dev | 08fe7195 | 5 | 1/0 | 25 / 2.5204 | 7756 | 1057 | 1254 |
| measured-dev | f7b1c952 | 4 | 0/1 | 20 / 2.6221 | 7792 | 1101 | 1247 |

The shower loss 1pXnuDYAj8r/4217 had **zero** takeovers in either run. Same seed,
but a frontier reply changed at 234 (0.8→0). Grounding gained a budget win on
5LpN3gDmAk7/17 (picture), offset by longer chest-of-drawers travel in JeFG25nYj2p;
measured-only depth lost the picture again. No joint improvement established.
Keep the provenance boundary (raw holes masked for target only), not a metric claim.
GdvgFV5R1Z5/83 lost 50 attempted side views: none had a goal. `9e36c7a3`
tests an observed-side stance on the recent verified ray, exact default/retry
planner, floor guard, fresh displaced check; not a shortcut through the obstacle.

### 2026-12-16 · Offline train diagnostics only

`fb7bcfdb` fixes rejected sofa/plant/table/TV counts (canonical vs output names,
no double-counting); native tensor fixture 5 rejected / one emitted. Pinned
full caption + stair, 0.35/0.25 token proposal/phrase gates, 0.80/0.40 output
gates. MobileSAM uses one prompt per box, both implementation paths use JPEG90.

`train-views-v2` / `acquisition-v1`: 290 distinct Mesa views, 9 train houses
disjoint from navigation starts. One-to-one IoU ≥0.5 against visible eligible
on-object boxes; negatives have no painted eligible target. 168+168 queries,
1,593 s CPU. Each entry below is **matched positive / negative views claiming**;
equal positive and negative denominators. These near-object images are selected.

| category | n each | current | add short query | short box precision |
|---|---:|---:|---:|---:|
| shower | 24 | 0/0 | 6/12 | 6/25 |
| seating | 21 | 0/0 | 11/15 | 12/49 |
| sink | 26 | 8/0 | 11/4 | 11/20 |
| chest of drawers | 24 | 3/0 | 5/2 | 5/7 |
| counter | 27 | 1/0 | 12/16 | 12/42 |
| plant | 20 | 2/0 | 6/2 | 6/9 |
| picture | 26 | 18/15 | 20/21 | 20/50 |

Reject indiscriminate retries (32 competing claims for seating, 22 for counter).
Picture: literal 0/0, direct photograph alias 16/14, localized retry adds 2/1.
In OFF, 127/130 wrong picture STOPs used main captures, not retry (old logs
cannot disambiguate aliases per box). Reject neutral verifier wording: identical
annotated positive/competing crops, 118→88 true and 36→20 false accepts at
0.15 (`verification-v1`, 239 s); 0.90 changes neither original count.

`agreement-check` on 7 additional train houses (144 queries, 419 CPU model s):
same-box corroboration (`1dcefe01`) improved seating 2/18→5/18, negatives 1→1,
matched boxes 2/3→5/6. Sink 5/26→10/26 but negatives 0→2 and precision 5/6→10/15:
**do not enable sink**. Whole-frame picture suppression alone lost 4/17 matches
while reducing negative views 13→8. `9d1a2720` instead requires an existing
spatially supported track for four-border direct aliases; all 219 remaining
negative checks in X7HyMhZNoso/96 were on such whole-frame boxes. Test in motion.

### 2026-12-16 · SAM × partition and further regressions

`sam-*` at `1dcefe01`, agreement off, 12 matched training starts per cell.
All 48 worker configurations agreed after removing GPU budget telemetry, the
partition selector and SAM implementation-specific packages/input/resize/CUDA
metadata. The checkpoint, wire, GPU, detector and Qwen identities, closing,
starts and protocol were fixed. Live frontier answers still vary.

| MobileSAM | partition | SR / SPL (%) | actions | VLM | wall s |
|---|---|---:|---:|---:|---:|
| native | baseline | 33.33 / 7.7378 | 3331 | 594 | 598 |
| native | cognav_cc | 41.67 / 7.1752 | 3548 | 643 | 612 |
| Ultralytics | baseline | 33.33 / 8.6753 | 3400 | 684 | 637 |
| Ultralytics | cognav_cc | 33.33 / 4.2037 | 3839 | 708 | 724 |

Switching to CogNav gained r1Q1Z4BcV1o/83 (sink) with both loaders but lost
B6ByNegPMKs/17 (table) with Ultralytics. No joint winner; no attribution of
historical changes to CogNav. Retain native/CogNav for continuity. `photo-dev`
on the same 12: 5/12, +0/−0, identical SPL, 3255 actions / 472 calls / 570 s.

`f897ec2e`: after 6 steps, only an established ID and footprint may persist
to 16, with a fixed anchor and fresh evidence required; an occluded point is
not a negative label. In state-dev only 3 verified gap releases were followed
by nearby evidence within ten steps. Erosion losses were rare (2); don't drop
erosion generally. A close first box can be useful or misleading: the train
seating near pass was in-zone, a chair sighting was >3 m out. Avoid claiming
gains from a shorter minimum range or retaining every provisional mask.

`ab846bef`: 8194nk5LbLH/29 had 459 blocked steps; Hybrid A* remembered them,
the unplanned waypoint fallback did not. X7HyMhZNoso/66 had 228 vetoed escape
steps after three small plane updates moved the anchor 0.501 m. Reuse lattice
refusals, rank only legal escape directions and start the existing trail return
before replacing the last valid plane. Never widen the floor bound. Two import
audit failures reproduced on a clean `23798488`; no allowlist was relaxed.

## Result
Pending. Track the best fully measured run separately from every subset.
