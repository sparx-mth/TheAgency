# HM3D v1 val -- GT validation of the current method (gt_validation_20261224)

Both arms: `--agent rpt --perception ground-truth`, cognav_cc frontier clustering, seed 17, simulator habitat-sim 0.2.4. Baseline: the November full-split GT run `hm3d_v1_gt_3b_vs_14b_stage1_qwen2_5_3b-instruct` (qwen2.5:3b, both LLM roles).

| run | episodes | SR [95% CI] | SPL [95% CI] | SoftSPL | DTG m | steps | agent errors |
|---|---|---|---|---|---|---|---|
| baseline (Nov GT) | 2000 | 0.714 [0.694, 0.734] | 0.374 [0.360, 0.388] | 0.385 | 3.10 | 256 | 0 |
| hm3d_gt_blip | 2000 of 2000 | 0.742 [0.723, 0.760] | 0.408 [0.394, 0.422] | 0.417 | 2.95 | 225 | 0 |
| hm3d_gt_vlm | 2000 of 2000 | 0.741 [0.722, 0.759] | 0.406 [0.392, 0.420] | 0.414 | 2.99 | 226 | 0 |

## Paired differences (same episode IDs; positive = the first run is better)

| comparison | paired episodes | dSR [95% CI] | dSPL [95% CI] |
|---|---|---|---|
| hm3d_gt_blip - baseline | 2000 | 0.028 [0.015, 0.042] | 0.034 [0.023, 0.045] |
| hm3d_gt_vlm - baseline | 2000 | 0.026 [0.013, 0.042] | 0.032 [0.021, 0.043] |
| hm3d_gt_blip - hm3d_gt_vlm | 2000 | 0.002 [-0.009, 0.012] | 0.002 [-0.006, 0.011] |

## Per category (SR)

| category | n | baseline | hm3d_gt_blip | hm3d_gt_vlm |
|---|---|---|---|---|
| bed | 433 | 0.642 | 0.656 | 0.656 |
| chair | 428 | 0.848 | 0.876 | 0.883 |
| plant | 84 | 0.619 | 0.619 | 0.643 |
| sofa | 376 | 0.811 | 0.816 | 0.809 |
| toilet | 398 | 0.656 | 0.686 | 0.678 |
| tv_monitor | 281 | 0.601 | 0.687 | 0.680 |

Both arms and the baseline run habitat-sim 0.2.4 with validated starts. Rows, step logs and console logs stay in `/home/user1/GIT/TheAgency/runs/gt_validation_20261224` on the machine that ran it.
