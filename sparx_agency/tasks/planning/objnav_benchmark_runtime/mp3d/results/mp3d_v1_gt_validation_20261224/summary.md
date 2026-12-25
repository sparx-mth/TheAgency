# MP3D v1 val -- GT validation of the current method (gt_validation_20261224)

Both arms: `--agent rpt --perception ground-truth`, cognav_cc frontier clustering, seed 17, simulator habitat-sim 0.2.4. Baseline: the November full-split GT run `mp3d_v1_gt_3b_vs_14b_stage1_qwen2_5_3b-instruct` (qwen2.5:3b, both LLM roles).

| run | episodes | SR [95% CI] | SPL [95% CI] | SoftSPL | DTG m | steps | agent errors |
|---|---|---|---|---|---|---|---|
| baseline (Nov GT) | 2195 | 0.647 [0.627, 0.667] | 0.296 [0.284, 0.307] | 0.322 | 3.97 | 255 | 0 |
| mp3d_gt_blip | 2195 of 2195 | 0.658 [0.638, 0.676] | 0.306 [0.295, 0.318] | 0.329 | 4.04 | 246 | 0 |
| mp3d_gt_vlm | 2195 of 2195 | 0.649 [0.629, 0.669] | 0.304 [0.293, 0.316] | 0.329 | 4.07 | 245 | 0 |

## Paired differences (same episode IDs; positive = the first run is better)

| comparison | paired episodes | dSR [95% CI] | dSPL [95% CI] |
|---|---|---|---|
| mp3d_gt_blip - baseline | 2195 | 0.011 [-0.003, 0.026] | 0.011 [0.002, 0.020] |
| mp3d_gt_vlm - baseline | 2195 | 0.002 [-0.011, 0.016] | 0.009 [-0.001, 0.018] |
| mp3d_gt_blip - mp3d_gt_vlm | 2195 | 0.009 [-0.002, 0.020] | 0.002 [-0.004, 0.009] |

## Per category (SR)

| category | n | baseline | mp3d_gt_blip | mp3d_gt_vlm |
|---|---|---|---|---|
| bathtub | 9 | 0.444 | 0.556 | 0.667 |
| bed | 48 | 0.333 | 0.312 | 0.292 |
| cabinet | 180 | 0.733 | 0.767 | 0.728 |
| chair | 434 | 0.608 | 0.618 | 0.620 |
| chest_of_drawers | 63 | 0.476 | 0.730 | 0.619 |
| clothes | 25 | 0.480 | 0.400 | 0.520 |
| counter | 66 | 0.500 | 0.545 | 0.515 |
| cushion | 239 | 0.782 | 0.766 | 0.766 |
| fireplace | 30 | 0.767 | 0.800 | 0.800 |
| gym_equipment | 44 | 0.091 | 0.068 | 0.068 |
| picture | 161 | 0.696 | 0.702 | 0.677 |
| plant | 87 | 0.517 | 0.448 | 0.506 |
| seating | 87 | 0.724 | 0.747 | 0.770 |
| shower | 70 | 0.657 | 0.643 | 0.614 |
| sink | 82 | 0.683 | 0.720 | 0.720 |
| sofa | 53 | 0.434 | 0.509 | 0.472 |
| stool | 68 | 0.559 | 0.603 | 0.544 |
| table | 340 | 0.859 | 0.838 | 0.826 |
| toilet | 28 | 0.286 | 0.500 | 0.500 |
| towel | 73 | 0.425 | 0.384 | 0.384 |
| tv_monitor | 8 | 0.125 | 0.000 | 0.125 |

Both arms and the baseline run habitat-sim 0.2.4 with validated starts. Rows, step logs and console logs stay in `/home/user1/GIT/TheAgency/runs/gt_validation_20261224` on the machine that ran it.
