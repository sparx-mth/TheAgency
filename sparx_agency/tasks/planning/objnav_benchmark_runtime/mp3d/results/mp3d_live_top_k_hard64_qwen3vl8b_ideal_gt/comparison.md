# Qwen3-VL 8B: four policies on MP3D hard-64

Exactly 64 matched starts and targets, eight scenes, Ideal GT boxes and masks, seed 17. All episodes count, including agent errors.

| Policy as run | SR | Mean SPL | Mean actions | VLM calls | 1-view | 2-view | 3-view | Mid-route RPT* replans | Timeouts | Failed STOPs | Agent errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Anchored pre-rigid (`5f4ffa3d`) | 24/64 (37.50%) | 0.1580 | 343.64 | 3864 | n/a | n/a | n/a | 648 | 29 | 11 | 0 |
| Anchored rigid (`f8535f2b`) | 26/64 (40.62%) | 0.1778 | 338.86 | 2462 | n/a | n/a | n/a | 69 | 27 | 10 | 1 |
| Anchored single-view (cap 1) | 24/64 (37.50%) | 0.1545 | 343.27 | 4809 | 4809 | 0 | 0 | 65 | 28 | 12 | 0 |
| Anchored progressive (cap 3) | 27/64 (42.19%) | 0.1762 | 334.39 | 8074 | 2290 | 1842 | 3942 | 372 | 24 | 13 | 0 |

**Paired differences (progressive minus comparator):**

| Comparator | Successes gained / lost | Change in SR (pp) | Change in SPL | Within-scene paired 95% bootstrap interval for change in SPL |
|---|---:|---:|---:|---:|
| Anchored single-view (cap 1) | 5 / 2 | +4.69 | +0.0217 | [-0.0110, +0.0567] |
| Anchored rigid (`f8535f2b`) | 6 / 5 | +1.56 | -0.0016 | [-0.0481, +0.0448] |
| Anchored pre-rigid (`5f4ffa3d`) | 8 / 5 | +4.69 | +0.0182 | [-0.0337, +0.0711] |

Calls are frontier request attempts; one multi-panel prompt is one call. `n/a` means the archive did not publish panel counts, not zero. Mid-route replans count solves on an unfinished leg, not necessarily a change of destination. Failed STOPs exclude forced agent-error STOPs.

The [archived 8B controls](https://github.com/sparx-mth/TheAgency/tree/87e3cf0687f6f6eec2bb920a2ebfdccd3fab926e/sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/results/mp3d_soft_commitment_hard64_qwen3vl8b_ideal_gt) both ran `frontier_lifecycle.mode=anchor`: the pre-rigid row is not a proximity-ID/legacy run. Their private Ollama was 0.40.18 (default vision-thinking setting for Qwen); the live cap arms ran on 0.40.16 with `LLM_VISION_THINK=0`. All four used digest `70e58e37beb15464e19aa903dedb2cba828b89c0fb186f75ff2738c7347b96eb`. Only top-1 versus top-3 isolates the view cap and its induced rescoring/replanning on the same runtime.

Within-scene paired bootstrap: 10,000 resamples, seed 17. These are navigation results on a deliberately hard subset, not a population ranking or a measurement of probability calibration.

[Episode pairs and terminations](episodes.csv) · [Provenance and unrounded results](metrics.json)

