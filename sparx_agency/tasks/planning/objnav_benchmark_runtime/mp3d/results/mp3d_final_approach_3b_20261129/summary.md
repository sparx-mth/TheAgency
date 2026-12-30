# MP3D v1: paired final approach on historical STOP near misses

The [0.4 m + sidestep policy](../../sets/policy_final_approach_recovery.json)
recovered **14** near misses relative to the live fix-off arm: **15/25**
succeeded versus **1/25**. All **29/32** fix-off control successes were
retained. This is the best **success count among the eight arms tested**,
not a collision-free improvement or a held-out MP3D score.

| Stop range | One oblique stride | Near successes / 25 | Control successes / 32 | Mean SPL near / control | Native collisions near / control |
|---:|:---:|---:|---:|:---:|:---:|
| 0.9 m | No (off) | 1 | 29 | .019 / .607 | 78 / 93 |
| 0.6 m | No | 8 | 29 | .205 / .579 | 78 / 101 |
| 0.5 m | No | 8 | 29 | .197 / .574 | 78 / 103 |
| 0.4 m | No | 8 | 29 | .197 / .570 | 78 / 104 |
| 0.9 m | Yes | 6 | 29 | .167 / .604 | 82 / 94 |
| 0.6 m | Yes | 14 | 29 | .363 / .571 | 82 / 103 |
| 0.5 m | Yes | 14 | 29 | .356 / .565 | 82 / 105 |
| 0.4 m | Yes | **15** | **29** | **.378** / .558 | 82 / 108 |

Of the 14 new successes, **9** were in the 12 early-range STOPs, **3** in
the 10 blocked-step cases and **2** in the 3 minimum-range cases. One
historically blocked episode already succeeded with the fix off and is
not credited as a recovery. Median near-miss final geodesic distance fell
from **0.182 m to 0.058 m**. The winner cost a median **0.50 m** of extra
path on retained control successes. Eleven controls incurred more native
contacts; a contact reported by the simulator is not necessarily a refused
forward step reported by the policy. No improved factorial arm matched the
baseline's collision counts in both cohorts.

**What was paired.** Each arm ran all 57 episodes from their published
starts. The disjoint cohorts are the IDs in `rank3_nearmiss_diagnosis.json`
and `phases.phase2` of the first Rank 3 batch manifest; no controls were
selected or excluded by their outcome in these runs. Same seed (17), RPT
frontier policy, ground-truth perception (64 px, 0.25 m on-object filter),
stair traversal off, bearing follow-up off, and no Rank 3 reposition code.
Success required an explicit STOP at **<0.1 m navmesh geodesic** from any
published goal viewpoint. Only the policy's range and sidestep flag varied;
the evaluator never supplied a goal position or viewpoint to the policy.
The floor-to-object range is an estimate, not the geodesic.

The 3B model answered new requests; identical scoped requests replayed
their recorded answers. This experiment-side pairing is separate from the
disabled inference-server prompt cache. All eight arms had identical pose
prefixes and terminal decisions through the point where the approach
could change; every scored start, input release and native success was
cross-checked. The predeclared selection rule required zero paired success
losses in both cohorts, then maximized near-miss gains. It did **not**
require unchanged path length or collision counts.

**Laptop execution.** One scene at a time; each episode worker pinned to
two cores. `qwen2.5vl:3b` Q4_K_M was fully GPU-resident (37/37 language
layers, CUDA vision) with `LLAMA_ARG_CACHE_RAM=0`. GPU peak **63 C** and
**5,337 MiB** device usage, below the 75 C pause / 82 C stop limits; no CPU
temperature cutoff. The 456 runs took **5 h 14 min**.

**Evidence.** [Episode ledger](episodes.csv) (join arms on `episode_id`);
[frozen IDs, model/source fingerprints and paired gains/losses](comparison.json).
Raw scene records, answer shards and telemetry are local under
`runs/mp3d_final_approach_3b_20261129/`. The measured candidate is commit
`ae86d8cd` on base `5c9a05eb`; the two closing-source hashes are in the
manifest. These validation episodes were used for selection: neither the
success gain nor the absence of success regressions generalizes by itself
to unseen episodes or learned perception.

## Can checking the straight stride eliminate the extra contacts?

One follow-up required observed body-clear floor for the straight stride
as well as for the oblique one. It reran all 57 starts, paired to the same
0.9 m fix-off episodes with matching search prefixes. The gate required a
near-miss gain, no lost successes **and no individual episode with more
native contacts than fix-off**. This additional gate was set before the
follow-up, not used to select the original factorial winner.

| Cohort | Fix-off successes | Guarded successes | Fix-off contacts | Guarded contacts | Episodes with more contacts |
|---|---:|---:|---:|---:|---:|
| Near misses | 1/25 | 14/25 | 78 | 76 | 3 |
| Controls | 29/32 | 29/32 | 93 | 101 | 7 |

The corrected controller attempted all 34 selected oblique strides (18
near, 16 control). It recovered **13** failures without losing a success,
but seven controls incurred extra contacts and mean control SPL fell from
0.607 to 0.559. An observed-clear cell is not a guarantee of clearance on
the simulator's navmesh. **No tested treatment passed both the recovery and
collision requirements.** Keep the 0.9 m straight approach as the default;
use the 0.4 m recovery profile only when that tradeoff is intended.

[Paired ledger](observed_stride.csv), [gate and verified source
fingerprint](observed_stride.json), [experimental patch](observed_stride.diff)
(against `ae86d8cd`, apply with `git apply --unidiff-zero`). The extra
guard was not added to the deployed settings. `primary_export_sha256`
identifies the linked `comparison.json`; the manifest's `primary_sha256`
identifies the same JSON as originally frozen, with one extra final newline.
The corrected measurement is
`runs/mp3d_final_clear_3b_20261130/`: same model and resource limits, peak
57 C, about 40 minutes. An earlier pilot turned back toward the target
instead of executing its selected sideways stride; its rows are excluded
from both the factorial and the corrected follow-up.
