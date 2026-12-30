# MP3D hard-64: controlled frontier commitment

Ideal GT boxes and masks, seed 17, `qwen3-vl:8b-instruct`, RTX 4090. All rows as run; agent errors count as failures.

| Arm | SR | Mean SPL | Mean actions | VLM calls | Mid-route RPT* replans | Timeouts | Failed STOPs | Errors | VLM failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 37/64 (57.81%) | 0.1849 | 314.44 | 3490 | 636 | 19 | 8 | 0 | 0 |
| rigid | 34/64 (53.12%) | 0.1928 | 311.44 | 1962 | 47 | 23 | 7 | 0 | 0 |
| soft | 38/64 (59.38%) | 0.2223 | 297.69 | 2308 | 694 | 21 | 5 | 0 | 0 |

