# ASCENT on full MP3D ObjectNav v1 val (mp3d_v1_ascent_official_seed17)

The released ASCENT ([8f7bbf90](https://github.com/Zeying-Gong/ascent/tree/8f7bbf906c84)) end to end: its own exploration, Qwen2.5-7B planner, BLIP-2 value map, detectors and PointNav. Seed 17.

| | episodes | SR | SPL |
|---|---:|---:|---:|
| **This run** | 2195 | **42.82%** [40.9, 44.9] | **17.69%** [16.7, 18.8] |
| Published (arXiv 2505.23019, Table VI) | 2195 | 44.5% | 15.5% |
| Difference | | -1.68 pp | +2.19 pp |

Brackets are 95% bootstrap intervals over episodes. Episodes scored as failures because the release crashed on them 4 times: 0.

## Conditions

- Same split, scenes, camera, body, actions, 500-step budget, navmesh rule and success rule (STOP within 0.1 m of a view point) as our MP3D runs; checked against `mp3d/protocol.py` before the first episode.
- Habitat-sim 0.3.1 and habitat-lab 0.3.1, as the release requires.
- Seed 17 for Habitat and the model host. Upstream's defaults are 100 (Habitat) and 2025 (Qwen, which decodes greedily).
- Every weight matched its SHA-256; checkout and submodules were at their pinned commits, unmodified.

## What differs from the release's own launcher

- One GPU (RTX 4090) instead of two: one host process serves the release's model classes, one thread each.
- RedNet and Places365 are served by that host (lossless arrays) instead of loaded in every worker.
- Qwen2.5-7B stays bf16; its token table and output head live in CPU RAM. An int8 copy ranks the vocabulary and the winners are scored from the full rows. 60 of 60 real prompts gave the identical answer.
- Client lockfiles replaced by the host's serialisation. A failed model request stops the worker; the release's Qwen client would answer "-1" and continue.
- No videos. Episodes run in chunks of 25 in 2 processes; the policy resets at every episode.
- GPU kernels and the rest of the machine are not the authors'; the release itself warns results vary.

## By goal

| | episodes | SR | SPL |
|---|---:|---:|---:|
| bathtub | 9 | 55.6% | 28.5% |
| bed | 48 | 25.0% | 14.7% |
| cabinet | 180 | 29.4% | 14.5% |
| chair | 434 | 65.2% | 27.4% |
| clothes | 25 | 40.0% | 19.5% |
| couch | 53 | 34.0% | 14.7% |
| counter | 66 | 12.1% | 2.1% |
| fireplace | 30 | 43.3% | 19.8% |
| framed photograph | 161 | 6.2% | 0.8% |
| gym equipment | 44 | 6.8% | 1.9% |
| nightstand | 63 | 25.4% | 9.5% |
| pillow | 239 | 47.7% | 22.1% |
| potted plant | 87 | 35.6% | 13.6% |
| seating | 87 | 64.4% | 6.8% |
| shower | 70 | 1.4% | 0.4% |
| sink | 82 | 24.4% | 8.0% |
| stool | 68 | 20.6% | 6.5% |
| table | 340 | 72.4% | 33.3% |
| toilet | 28 | 53.6% | 22.2% |
| towel | 73 | 15.1% | 5.1% |
| tv | 8 | 12.5% | 9.3% |

## By scene

| | episodes | SR | SPL |
|---|---:|---:|---:|
| 2azQ1b91cZZ | 200 | 45.5% | 19.8% |
| 8194nk5LbLH | 201 | 17.4% | 7.6% |
| EU6Fwq7SyZv | 198 | 34.3% | 15.7% |
| QUCTc6BB5sX | 197 | 41.1% | 15.3% |
| TbHJrupSAjP | 200 | 34.5% | 14.1% |
| X7HyMhZNoso | 200 | 18.5% | 8.4% |
| Z6MFQCViBuw | 200 | 51.0% | 21.3% |
| oLBMNvg9in8 | 201 | 39.3% | 15.7% |
| pLe4wQe7qrG | 200 | 85.0% | 34.3% |
| x8F5xyUWy9e | 200 | 46.5% | 17.2% |
| zsNo4HB9uLZ | 198 | 58.1% | 25.3% |

## How episodes ended (upstream's own classification)

| cause | episodes |
|---|---:|
| did_not_fail | 940 |
| false_positive | 550 |
| never_saw_target_did_not_travel_stairs_likely_infeasible | 365 |
| false_negative | 109 |
| never_saw_target_did_not_travel_stairs_feasible | 104 |
| never_saw_target_traveled_stairs_likely_infeasible | 79 |
| never_saw_target_traveled_stairs_feasible | 40 |
| bad_stop_true_positive | 7 |
| timeout_true_positive | 1 |

## Cost

566668 simulator steps, 17347 Qwen calls, 76.5 worker-hours; finished 2027-01-02 07:09:49.

Worker crashes recorded: 0.
