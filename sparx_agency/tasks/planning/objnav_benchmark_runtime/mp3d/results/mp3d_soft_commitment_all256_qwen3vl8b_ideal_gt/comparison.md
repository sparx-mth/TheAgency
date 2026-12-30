# MP3D hard-128 + easy-128: pooled 256

All 256 unique paired starts (768 as-run rollouts). The 128 hard starts are the original 64 plus the second 64, counted only once. The easy set contributes 128 more. Agent errors are failures; VLM calls and mid-route RPT* replans are totals.

| Policy | SR | Mean SPL | Mean actions | VLM calls | Mid-route replans | Timeouts | Failed STOPs | Errors | VLM failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 182/256 (71.09%) | 0.2954 | 203.70 | 9727 | 1419 | 50 | 24 | 0 | 0 |
| rigid | 183/256 (71.48%) | 0.3070 | 198.04 | 5197 | 122 | 51 | 21 | 1 | 0 |
| soft | 181/256 (70.70%) | 0.3011 | 198.59 | 6124 | 1680 | 51 | 23 | 1 | 0 |

## Paired inference on 256 starts

| Contrast | Gained/lost | ΔSR pp [95% CI] | McNemar p | Holm p | ΔSPL [95% CI] | Sign-flip p | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| rigid − baseline | 14/13 | +0.3906 [-3.5156, +4.2969] | 1.00000 | 1.00000 | +0.0116 [-0.0072, +0.0306] | 0.24176 | 1.00000 |
| soft − baseline | 13/14 | -0.3906 [-4.2969, +3.1250] | 1.00000 | 1.00000 | +0.0057 [-0.0112, +0.0224] | 0.55317 | 1.00000 |
| soft − rigid | 13/15 | -0.7812 [-4.6875, +3.1250] | 0.85055 | 1.00000 | -0.0058 [-0.0224, +0.0107] | 0.53540 | 1.00000 |

Two-sided exact McNemar for SR; 100,000 within-episode sign flips for mean SPL. Holm family-wise α=0.05 across all six tests. Pointwise 95% CIs use 10,000 paired bootstraps within each of the eight houses and each source cohort (original hard, replicated hard, easy).

## Comparability and decision

- Zero duplicate IDs or shared spawn positions between hard and easy. Closest cross-cohort spawn in one house: 0.2747 m.
- Same source fingerprint per policy, Qwen3-VL 8B Instruct Q4_K_M model digest, Ideal GT boxes/masks, anchor score-once, seed 17, 500 actions, required STOP within 0.10 m, Habitat-Sim 0.2.4, Ollama 0.40.18, RTX 4090 and two VLM slots. Original hard / replication / easy admitted 6 / 5 / 5 workers.
- Original hard-64 softened checkout was 3fa81dab-dirty; its evaluated Python fingerprint matches the later committed 87e3cf06 (a296e924fa73…).
- Deliberate selection difference: hard starts were enriched for historical failures or low SPL; easy starts were the 16 shortest eligible same-storey starts per house. The 50:50 mixture is not a random full-validation estimate.
- No policy pair was significant on either primary endpoint at 0.05. Efficiency tie-break: **rigid** minimizes both total VLM requests and mid-route replans. Nonsignificance does not establish equivalence.

[256 episode triples](episodes.csv) · [Unrounded results and verification](statistics.json)
