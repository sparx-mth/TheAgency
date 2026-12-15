# MP3D easy-128: controlled frontier commitment

Baseline `5f4ffa3d`, rigid `f8535f2b`, softened `87e3cf06`. Ideal GT boxes and masks, seed 17, 500 actions, `qwen3-vl:8b-instruct` on the RTX 4090. All rows as run; agent errors count as failures.

16 shortest eligible agent-navmesh geodesics to the nearest target viewpoint per original house; ties by episode ID. Navigable floor start outside 0.10 m, goal on the start storey, whole path within 0.20 m of spawn elevation, agreement with published distance within 1 mm. Exclude hard-128 and earlier tuning IDs; reject same-house start positions within 1 cm of a hard or already selected easy start regardless of orientation/category. No policy outcomes used.

Geodesic min/median/max: 1.002 / 1.810 / 4.669 m. Zero prior IDs or spawns reused; nearest same-house easy–hard spawn separation 0.2747 m. This is a short-distance cohort, not a random val sample.

| Policy | SR | Mean SPL | Mean actions | VLM calls | Mid-route replans | Timeouts | Failed STOPs | Errors | VLM failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 121/128 (94.53%) | 0.4193 | 78.37 | 2373 | 135 | 2 | 5 | 0 | 0 |
| rigid | 123/128 (96.09%) | 0.4287 | 70.92 | 773 | 6 | 1 | 4 | 0 | 0 |
| soft | 121/128 (94.53%) | 0.4219 | 76.58 | 978 | 178 | 2 | 5 | 0 | 0 |

Counts are totals; steps and SPL are per-episode means.

## Paired tests

| Contrast | Gained/lost | ΔSR pp [95% CI] | McNemar p | Holm p | ΔSPL [95% CI] | Sign-flip p | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| rigid − baseline | 2/0 | +1.5625 [+0.0000, +3.9062] | 0.50000 | 1.00000 | +0.0094 [-0.0008, +0.0222] | 0.14514 | 0.87083 |
| soft − baseline | 0/0 | +0.0000 [+0.0000, +0.0000] | 1.00000 | 1.00000 | +0.0026 [-0.0074, +0.0115] | 0.65075 | 1.00000 |
| soft − rigid | 0/2 | -1.5625 [-3.9062, +0.0000] | 0.50000 | 1.00000 | -0.0068 [-0.0196, +0.0039] | 0.31289 | 1.00000 |

Exact McNemar for SR; 100,000 paired sign-flips of episode SPL differences. Two-sided tests, Holm family-wise α=0.05 across all six. Intervals are pointwise 95% paired bootstraps within house (10,000 resamples). Nonsignificance is not equivalence.

## Decision

Contenders: baseline, rigid, soft. Winner(s): rigid. Rule: fewest VLM calls and mid-route replans.

[Per-start outcomes](episodes.csv) · [Frozen selection](selection.csv) · [Overlap audit](overlap.json) · [Full-precision inference](statistics.json)
