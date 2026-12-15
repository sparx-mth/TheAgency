# MP3D hard-64: controlled frontier commitment

Ideal GT boxes and masks, seed 17, `qwen3-vl:8b-instruct`, RTX 4090. All rows as run; agent errors count as failures.

| Arm | SR | Mean SPL | Mean actions | VLM calls | Mid-route RPT* replans | Timeouts | Failed STOPs | Errors | VLM failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 24/64 (37.50%) | 0.1580 | 343.64 | 3864 | 648 | 29 | 11 | 0 | 0 |
| rigid | 26/64 (40.62%) | 0.1778 | 338.86 | 2462 | 69 | 27 | 10 | 1 | 0 |
| soft | 22/64 (34.38%) | 0.1385 | 343.52 | 2838 | 808 | 28 | 13 | 1 | 0 |

