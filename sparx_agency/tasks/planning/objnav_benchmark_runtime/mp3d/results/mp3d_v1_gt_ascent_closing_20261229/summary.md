# MP3D v1 val: ground truth through ASCENT's released closing (mp3d_v1_gt_ascent_closing_20261229)

**PASS** against the bar fixed before the run (SR >= 0.62 and SPL >= 0.28, for "roughly 65 / 30").

| episodes | SR [95% CI] | SPL [95% CI] | SoftSPL | DTG m | steps | agent errors |
|---|---|---|---|---|---|---|
| 2195 of 2195 | 0.621 [0.600, 0.641] | 0.292 [0.280, 0.303] | 0.328 | 4.03 | 245 | 0 |

## Same episodes, other arms (SR / SPL %)

| other arm | shared | this run | other | dSR [95% CI] | dSPL [95% CI] | only this won / only other won | McNemar p |
|---|---|---|---|---|---|---|---|
| GT, legacy closing, sim 0.2.4 (`mp3d_gt_blip`) | 2195 | 62.1 / 29.2 | 65.8 / 30.6 | -0.037 [-0.054, -0.020] | -0.014 [-0.025, -0.005] | 136 / 217 | 1.9e-05 |
| detector, ASCENT closing, sim 0.3.1, Qwen frontiers (Hybrid, partial) | 1543 | 56.6 / 26.4 | 33.1 / 12.9 | 0.235 [0.208, 0.261] | 0.134 [0.121, 0.147] | 437 / 75 | 3.8e-63 |
| detector, ASCENT closing, sim 0.3.1, BLIP-2 frontiers (partial) | 579 | 52.3 / 25.5 | 32.1 / 13.1 | 0.202 [0.164, 0.242] | 0.124 [0.104, 0.146] | 132 / 15 | 1.5e-24 |
| detector, custom closing, sim 0.2.4 (pruning OFF) | 2195 | 62.1 / 29.2 | 37.3 / 14.6 | 0.248 [0.226, 0.269] | 0.146 [0.133, 0.158] | 621 / 77 | 1.5e-106 |

The legacy arm differs in closing **and** simulator; the detector rows differ in perception (the first one also in frontier scorer).

## Per category (SR)

| category | n | this run | GT, legacy closing |
|---|---|---|---|
| bathtub | 9 | 55.6 | 55.6 |
| bed | 48 | 45.8 | 31.2 |
| cabinet | 180 | 76.7 | 76.7 |
| chair | 434 | 65.9 | 61.8 |
| chest_of_drawers | 63 | 46.0 | 73.0 |
| clothes | 25 | 52.0 | 40.0 |
| counter | 66 | 45.5 | 54.5 |
| cushion | 239 | 68.2 | 76.6 |
| fireplace | 30 | 73.3 | 80.0 |
| gym_equipment | 44 | 13.6 | 6.8 |
| picture | 161 | 55.3 | 70.2 |
| plant | 87 | 42.5 | 44.8 |
| seating | 87 | 57.5 | 74.7 |
| shower | 70 | 68.6 | 64.3 |
| sink | 82 | 52.4 | 72.0 |
| sofa | 53 | 50.9 | 50.9 |
| stool | 68 | 52.9 | 60.3 |
| table | 340 | 82.4 | 83.8 |
| toilet | 28 | 42.9 | 50.0 |
| towel | 73 | 35.6 | 38.4 |
| tv_monitor | 8 | 12.5 | 0.0 |

## How episodes ended

| ASCENT gate | successes | failures |
|---|---|---|
| close_range | 1035 | 59 |
| budget | 14 | 632 |
| near_delta | 313 | 90 |
| pointnav | 1 | 30 |
| exploration ended | 0 | 21 |

## Checked on every shard

- 222 shards, 0 contract violations.
- Starts: 2195 of 2195 reproduce the published geodesic within 1 mm; worst 0.0000 m; every shard accepted.
- Contract: `method.ascent_runtime.simulator.version` = `0.3.1`, `reference_habitat_sim_version_match` = `True`, `starts_validated` = `True`, `published_geodesic_agreement.accepted` = `True`, `protocol.navmesh` = `agent`, `method.target_closing.method` = `ascent`, `method.ascent_closing.implementation` = `Ascent_Policy.act`, `method.ascent_closing.verification` = `BLIP-2 pretrain ITC`, `method.ascent_closing.controller` = `WrappedPointNavResNetPolicy`, `method.ascent_runtime.packages.profile` = `release`, `method.perception` = `ground-truth`, `method.ground_truth_semantics` = `True`, `method.detector.metadata.backend` = `ground_truth`, `method.segmenter.metadata.backend` = `ground_truth`, `method.detector.metadata.detector_config.judge_beyond_range` = `True`, `method.ground_truth.min_pixels` = `64`, `method.ground_truth.on_object_m` = `0.25`, `method.llm.backend` = `blip2`, `method.frontier_search.lifecycle.partition` = `cognav_cc`, `seed` = `17`.
- Code: `f6b1900f` plus `source.diff` beside this file. Raw step logs: `/home/user1/GIT/TheAgency/runs/mp3d_gt_ascent_closing_20261229/arm` on the machine that ran it.
