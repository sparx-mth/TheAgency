# MP3D hard-64: live top-1 versus progressive top-3

The [four-arm report, paired episode CSV and metrics](../../../sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/results/mp3d_live_top_k_hard64_qwen3vl8b_ideal_gt/comparison.md)
cover the same 64 published starts and targets. The two fresh `rpt` arms use Ideal GT boxes and masks,
seed 17, `qwen3-vl:8b-instruct`, and one frozen working tree: HEAD `2b50b4096503427e5e0d185ec941466d4607dfd9`
plus the Python sources fingerprinted `587992da9a337416c0e3236f3c0e155aaed296881f98e4cda6978fc921824880`.
The archived pre-rigid and rigid controls are from `87e3cf0687f6f6eec2bb920a2ebfdccd3fab926e`; both ran in anchor mode.

Top-3 solved 27/64 at 0.1762 SPL versus 24/64 at 0.1545 for top-1 (5 gained, 2 lost). It solved
one more start than rigid, but did not exceed rigid's 0.1778 SPL and used 3.28 times as many VLM calls.
The paired intervals include zero. These outcomes do not establish probability calibration.
The ledger recorded three views on the actual birth step for 2,519 IDs and successful upgrades of
1,287 (1 to 2), 56 (1 to 3), and 1,347 (2 to 3). Neither fresh arm had agent errors or VLM failures.

Run root: `runs/mp3d_hard64_qwen3vl8b_live/`. Five admitted workers shared two private inference slots;
the measured run used eight episodes per scene worker, not the later two-episode scheduling default.
It finished on 2026-12-03 at 12:11 local (UTC+02). The 537 utilization samples peaked at 13,121 MiB
total GPU memory used and 18.3 GiB host RAM used.
