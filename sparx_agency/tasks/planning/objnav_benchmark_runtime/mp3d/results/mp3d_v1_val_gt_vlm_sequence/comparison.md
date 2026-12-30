# MP3D v1 val: changing the frontier VLM under ground-truth perception

Each model scored the same 2,195 episode IDs and targets across all 11 scenes. The three new runs finished in sequence on 2026-11-28 at 08:04 UTC: 6,585 scored episodes, no duplicate episodes within a run, and no agent errors. These are ground-truth perception upper bounds, not publishable benchmark scores.

| Frontier VLM | Successes / 2,195 | SR ↑ | SPL ↑ | SoftSPL ↑ | DTG (m) ↓ |
|---|---:|---:|---:|---:|---:|
| `qwen2.5vl:7b` (historical) | 1,387 | 0.6319 | 0.2960 | 0.3212 | 4.082 |
| `qwen3-vl:8b-instruct` | 1,414 | 0.6442 | **0.3085** | 0.3324 | 4.010 |
| `gemma4:12b-it-qat` | 1,388 | 0.6323 | 0.3008 | 0.3273 | 4.085 |
| `gemma4:26b-a4b-it-qat` | **1,419** | **0.6465** | 0.3062 | **0.3329** | **3.880** |

Gemma 26B succeeded on five more episodes than Qwen3 8B; Qwen3 had the highest path-length-weighted success (SPL). These are observed differences on this split, not a significance claim.

**Controls:** the historical frontier policy (`5781b697` plus image-request transport from `7b068f51`), seed 17, simulator perception instead of YOLO/SAM, 4,096-token context and 32-token output cap. Both Gemmas used `LLM_VISION_THINK=0`. The three new arms ran on Ollama 0.40.18; the [7B reference](../mp3d_v1_val_4090/analysis.md) used 0.21.1, so it is not a same-runtime control.

**Verification:** the SR, SPL, SoftSPL, and mean distance to goal (DTG) above were checked against the merged episode journals. The per-arm journals, `campaign_summary.json` files and logs remain under `runs/mp3d_v1_val_gt_vlm_sequence/` on the workstation. See the [run instructions](../../README.md#reproduce-the-7b-policy-with-three-other-frontier-vlms-4090-workstation).
