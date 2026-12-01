# Hard-400 MP3D: paired visual frontier search

Interim, NOT the final 400-start comparison at 2026-12-01T12:12:35Z. **298 identical starts per arm** across all four models. 2,580/3,200 simulator runs in the latest heartbeat. GT target/stair perception upper bound.

| VLM | Policy | SR | SPL | Commanded drift >1.5 m | Weak upgraded | Calls/100 actions | GT direction agreement |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5vl:7b | Baseline | 0.5906 | 0.2016 | 24.75% | 0/7459 | 10.92 | 0.4781 |
| qwen2.5vl:7b | A+B, gain .08 | 0.5772 | 0.2168 | 0.00% | 2423/13177 | 22.15 | 0.4929 |
| qwen3-vl:8b-instruct | Baseline | 0.6107 | 0.2207 | 27.07% | 0/7220 | 11.19 | 0.5099 |
| qwen3-vl:8b-instruct | A+B, gain .08 | 0.6007 | 0.2250 | 0.00% | 2415/12667 | 22.08 | 0.5073 |
| gemma4:12b-it-qat | Baseline | 0.5235 | 0.1826 | 24.57% | 0/7544 | 10.81 | 0.5060 |
| gemma4:12b-it-qat | A+B, gain .08 | 0.5772 | 0.2196 | 0.00% | 2531/12652 | 22.53 | 0.5098 |
| gemma4:26b-a4b-it-qat | Baseline | 0.6007 | 0.1978 | 24.98% | 0/7442 | 11.13 | 0.5113 |
| gemma4:26b-a4b-it-qat | A+B, gain .08 | 0.6074 | 0.2341 | 0.00% | 2496/12701 | 23.00 | 0.5179 |

## Switching and end-task effects
Insufficient completed pairs for the pre-specified analysis. No damping decision yet.

Rates and intervals use paired episode units, not 3,200 independent starts. Selection deliberately used failures on older baseline runs; these estimates apply only to the hard cohort. GT directions never enter navigation. Forced ID changes at discovery are not oscillations. Switching associations are not causal. See `metrics.json` for counts, ties, measured denominators, service failures and paired intervals.
