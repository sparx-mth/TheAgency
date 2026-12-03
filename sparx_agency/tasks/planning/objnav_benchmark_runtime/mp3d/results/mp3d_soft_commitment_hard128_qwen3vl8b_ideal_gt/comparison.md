# MP3D hard-128: independent replication and pooled as-run results

Three policies per start: baseline `5f4ffa3d`, rigid `f8535f2b`, softened `87e3cf06`.
Identical source fingerprints across cohorts, Ideal GT boxes/masks, seed 17, Qwen3-VL 8B on RTX 4090.
Eight distinct starts per house per cohort; zero overlap. All errors are failures; counts are totals.

## Additional 64 only

| Policy | SR | Mean SPL | Mean actions | VLM calls | Mid-route replans | Timeouts | Failed STOPs | Errors | VLM failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 37/64 (57.81%) | 0.1849 | 314.44 | 3490 | 636 | 19 | 8 | 0 | 0 |
| rigid | 34/64 (53.12%) | 0.1928 | 311.44 | 1962 | 47 | 23 | 7 | 0 | 0 |
| soft | 38/64 (59.38%) | 0.2223 | 297.69 | 2308 | 694 | 21 | 5 | 0 | 0 |

## Combined 128

| Policy | SR | Mean SPL | Mean actions | VLM calls | Mid-route replans | Timeouts | Failed STOPs | Errors | VLM failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 61/128 (47.66%) | 0.1715 | 329.04 | 7354 | 1284 | 48 | 19 | 0 | 0 |
| rigid | 60/128 (46.88%) | 0.1853 | 325.15 | 4424 | 116 | 50 | 17 | 1 | 0 |
| soft | 60/128 (46.88%) | 0.1804 | 320.60 | 5146 | 1502 | 49 | 18 | 1 | 0 |

## Primary paired tests (right minus left)

| Contrast | Gained/lost | ΔSR pp [95% CI] | McNemar p | Holm p | ΔSPL [95% CI] | Sign-flip p | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| rigid − baseline | 12/13 | -0.7812 [-8.5938, +7.0312] | 1.00000 | 1.00000 | +0.0138 [-0.0219, +0.0497] | 0.46526 | 1.00000 |
| soft − baseline | 13/14 | -0.7812 [-7.8125, +6.2500] | 1.00000 | 1.00000 | +0.0089 [-0.0247, +0.0420] | 0.63250 | 1.00000 |
| soft − rigid | 13/13 | +0.0000 [-7.0312, +7.0312] | 1.00000 | 1.00000 | -0.0049 [-0.0365, +0.0253] | 0.78524 | 1.00000 |

Two-sided exact McNemar for SR; 100,000 paired random sign flips of episode SPL differences. Holm family-wise α=0.05 across all six primary tests. Intervals are pointwise paired percentile bootstraps (10,000 resamples within cohort and scene). A failure has zero SPL, including an agent exception.

These are historically failure/low-SPL-enriched starts from eight houses, not a population-weighted MP3D validation score. The new cohort is independent of the first by episode, not by scene. The pooled analysis includes the previously inspected first cohort. A nonsignificant difference is not equivalence.

[Per-episode triples](episodes.csv) · [Unrounded tests and intervals](statistics.json)
