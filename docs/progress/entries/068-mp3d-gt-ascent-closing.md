# 068 - Ground truth through ASCENT's released closing

**Branch:** `integration/objectnav-nadav`
**Status:** done
**Roadmap item:** [Closing or detector](../ROADMAP.md#now)

## Goal
Run GT boxes and masks through ASCENT's released closing (memory, BLIP-2 check, PointNav, rejection, STOP) on
Habitat 0.3.1, over all 2,195 MP3D v1 val starts.

## Why
GT runs used our `legacy` closing on 0.2.4; ASCENT's closing only ever ran behind the detector, on 0.3.1. The gap
between them mixes perception, closing and simulator.

**Bar, fixed before the full run:** SR >= 62 % and SPL >= 28 % ("roughly 65 / 30").
- Met: the closing integration works; look at the detector and at exploration.
- Missed: compare failures with the paired `mp3d_gt_blip` episodes, by ASCENT stop gate.

## Steps
- [x] Replace only the actor's three perception clients; keep everything else the release's.
- [x] Render annotations in ASCENT's own Lab environment; RGB, depth and navmesh unchanged.
- [x] Find and fix two label faults (misplaced annotation mesh, paint past the depth range), see [LESSONS](../../../LESSONS.md).
- [x] 17 sanity episodes across four scenes before launch.
- [x] Full split, with the contract checked on every shard.

## Notes
- Same GT definition as `mp3d_gt_blip` (64 px, 0.25 m on-object), plus the ray check past the depth range.
- Frontiers are BLIP-2, as in that reference and today's default. The partial Hybrid run used Qwen3-VL instead.
- A pass does not isolate the simulator by itself: closing and simulator change together against the reference. If the
  result is low, `--policy-config presets/ascent-legacy-closing.json` with the same flags is the arm that separates them.

## Result
<!-- result -->
**PASS**: SR 62.1%, SPL 29.2% on 2195 of 2195 episodes. [Full tables](../../../sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/results/mp3d_v1_gt_ascent_closing_20261229/summary.md).
