# MP3D: corrected ASCENT on the 698 original paired losses

Conditional cohort only: same 698 official starts where Ideal GT won and the original detector lost.

| Arm | N | SR | SPL | Out-of-zone target STOPs | Mean steps |
|---|---:|---:|---:|---:|---:|
| Original | 698 | 0.0000 | 0.0000 | 280 | 341.37 |
| Corrected | 698 | 0.1862 | 0.0650 | 292 | 270.13 |
| Weights-only snapshot | 120 | 0.0833 | 0.0252 | 58 | 279.83 |
| Corrected on those snapshot IDs | 120 | 0.1917 | 0.0663 | 62 | 228.68 |
| Finished weights-only | 698 | 0.0688 | 0.0276 | 271 | 326.69 |
| Corrected on matched finished native IDs | 698 | 0.1862 | 0.0650 | 292 | 270.13 |

Corrected: 130 successes, 568 failures, 0 agent errors. Vs original: +130. Vs snapshot: 19 gained − 6 lost = +13 on 120 matched starts.
Vs finished native: 99 gained − 17 lost = +82 on 698 matched starts.

[Still-failed IDs](still_failed_ids.txt) · [every episode](episodes.csv) · [stage counts](stage_counts.json) · [complete comparisons and receipts](summary.json).
Blank snapshot cells mean unscored in that snapshot, not failures. Raw decision traces stay in the isolated run directory.
