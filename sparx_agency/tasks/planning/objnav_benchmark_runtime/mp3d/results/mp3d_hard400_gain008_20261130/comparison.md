# Hard-400 MP3D: paired visual frontier search

Final at 2026-12-01T17:46:15Z. **400 identical starts per arm** across all four models. 3,200/3,200 simulator runs in the latest heartbeat. GT target/stair perception upper bound.

| VLM | Policy | SR | SPL | Commanded drift >1.5 m | Weak upgraded | Calls/100 actions | GT direction agreement |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5vl:7b | Baseline | 0.5750 | 0.1962 | 24.95% | 0/9966 | 10.87 | 0.4841 |
| qwen2.5vl:7b | A+B, gain .08 | 0.5700 | 0.2169 | 0.00% | 3204/17727 | 22.25 | 0.4936 |
| qwen3-vl:8b-instruct | Baseline | 0.5850 | 0.2078 | 27.27% | 0/9787 | 11.08 | 0.5117 |
| qwen3-vl:8b-instruct | A+B, gain .08 | 0.5775 | 0.2186 | 0.00% | 3174/16639 | 21.64 | 0.5083 |
| gemma4:12b-it-qat | Baseline | 0.5500 | 0.1861 | 24.73% | 0/10165 | 10.88 | 0.5087 |
| gemma4:12b-it-qat | A+B, gain .08 | 0.5600 | 0.2161 | 0.00% | 3306/16672 | 22.30 | 0.5151 |
| gemma4:26b-a4b-it-qat | Baseline | 0.5825 | 0.1933 | 26.00% | 0/9950 | 11.14 | 0.5141 |
| gemma4:26b-a4b-it-qat | A+B, gain .08 | 0.6100 | 0.2355 | 0.00% | 3316/17688 | 24.17 | 0.5178 |

## Switching and end-task effects
- **qwen2.5vl:7b:** ΔSR -0.0050, ΔSPL +0.0207; 53 gained, 55 lost. Still-live switches/100 follow 0.1133 → 0.6695; rapid live reversals/100 0.0000 → 0.0064, paired 95% delta interval [0.0020926275458682314, 0.011973848028241186]. 1/55 lost starts had a rapid live reversal. A separate switch-margin ablation is warranted; never delay retirement handoffs.
- **qwen3-vl:8b-instruct:** ΔSR -0.0075, ΔSPL +0.0108; 51 gained, 54 lost. Still-live switches/100 follow 0.1108 → 0.5858; rapid live reversals/100 0.0000 → 0.0022, paired 95% delta interval [0.0, 0.005515984498878477]. 1/54 lost starts had a rapid live reversal. No clear increase in discretionary rapid reversals; do not introduce blanket damping.
- **gemma4:12b-it-qat:** ΔSR +0.0100, ΔSPL +0.0300; 55 gained, 51 lost. Still-live switches/100 follow 0.0888 → 0.6436; rapid live reversals/100 0.0000 → 0.0054, paired 95% delta interval [0.001090067371327063, 0.010545862144636625]. 0/51 lost starts had a rapid live reversal. Rapid discretionary reversals increased, but this comparison does not establish an end-task penalty.
- **gemma4:26b-a4b-it-qat:** ΔSR +0.0275, ΔSPL +0.0422; 60 gained, 49 lost. Still-live switches/100 follow 0.1032 → 0.7938; rapid live reversals/100 0.0000 → 0.0022, paired 95% delta interval [0.0, 0.005727973935720592]. 0/49 lost starts had a rapid live reversal. No clear increase in discretionary rapid reversals; do not introduce blanket damping.

Rates and intervals use paired episode units, not 3,200 independent starts. Selection deliberately used failures on older baseline runs; these estimates apply only to the hard cohort. GT directions never enter navigation. Forced ID changes at discovery are not oscillations. Switching associations are not causal. See `metrics.json` for counts, ties, measured denominators, service failures and paired intervals.
