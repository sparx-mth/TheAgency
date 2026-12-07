# 054 – Full stable ZSON validation

**Policy branch:** `feat/objnav-vlm-frontiers-nadav` at `681f3956`

**Status:** in progress (6/8 full runs verified as of 2026-12-07 13:37 UTC)

**Roadmap item:** [Full stable ZSON validation](../ROADMAP.md#now)

## Goal
Run eight fresh full v1 validation arms, with one active model and dataset at a time. Compare the repository's default visual `rpt` policy (anchor scoring, Rigid commitment) under its established Ideal GT perception protocol. These are diagnostic results, not detector-based leaderboard scores.

## Why
The previous full comparison used an older policy and a historical 7B reference. Subset experiments cannot substitute for these full splits.

## Steps
- [x] Check the private weights, semantic datasets, machine headroom and stable default. Pin the source independently of the editor checkout.
- [x] Start the detached supervisor and verify real video-free episode checkpoints.
- [x] Verify all 2,195 MP3D IDs per model before admitting HM3D.
- [ ] Verify all 2,000 HM3D IDs per model; retain the final eight-arm summary.

## Notes
- 2026-12-03: Qwen2.5-VL 7B → Qwen3-VL 8B Instruct → Gemma 4 12B IT QAT → Gemma 4 26B-A4B IT QAT, in each phase. Seed 17; official starts including failures; no historical rows or cross-arm answer replay. Primary metrics: SR and SPL. Output root: `runs/zson_weekend_20261203/`.
- 13:29 UTC: `zson-weekend-20261203.service` started the fresh MP3D 7B arm (112 shards). The two-slot image probe peaked at 7,504 MiB before renderers. The first verified checkpoint, `2azQ1b91cZZ/000000`, contains a 271-action STOP, score, trajectory, steps, map and evaluator diagnostics. Answer files contain real, episode-scoped image requests. No video.
- The run is enabled for user-manager startup with lingering. Subsequent admission uses settled samples, both host and service-group RAM headroom, a per-model VRAM ceiling and bounded VLM queue depth; see `admission.log` and the live `jobs` file. No worker was restarted to raise concurrency.
- Both primary journal layouts passed an interrupted-artifact plus torn-score resume test: only the missing ID ran again. 87 targeted tests passed; the 7 new checks also passed under the Habitat interpreter. `status.json` is live progress, not the final result. Only `complete.json` denotes eight verified arms.

## Verified results as of 2026-12-07 13:37 UTC

Only full v1 validation runs appear below. Within each dataset, every row covers the same official starts with Ideal GT perception: 2,195 on MP3D and 2,000 on HM3D. Agent errors remain in the denominator. No VLM failures were recorded in these six runs.

| Dataset | Model | Successes | SR | SPL | VLM calls | Agent errors |
|---|---|---:|---:|---:|---:|---:|
| MP3D | Qwen2.5-VL 7B | 1,446 | 65.88% | 0.3045 | 45,040 | 2 |
| MP3D | Qwen3-VL 8B Instruct | 1,428 | 65.06% | 0.3047 | 45,142 | 1 |
| MP3D | Gemma 4 12B IT QAT | 1,433 | 65.28% | 0.3070 | 45,511 | 0 |
| MP3D | Gemma 4 26B-A4B IT QAT | 1,448 | 65.97% | 0.3099 | 45,213 | 1 |
| HM3D | Qwen2.5-VL 7B | 1,473 | 73.65% | 0.4019 | 36,848 | 0 |
| HM3D | Qwen3-VL 8B Instruct | 1,493 | 74.65% | 0.4117 | 36,073 | 0 |

The MP3D Gemma 4 26B-A4B run stopped at 1,413 committed starts on December 5 at 04:04 UTC after a host driver update. It resumed on December 6 at 09:51 UTC with the original model digest, GPU rendering and source fingerprint, using authenticated process-local driver libraries. Its 2,195 unique starts were verified at 15:17 UTC before the first HM3D run started.

At the December 7 checkpoint, HM3D Gemma 4 12B had saved 1,597 of 2,000 episodes (14,377 of 16,780 across the campaign). HM3D Gemma 4 26B-A4B had not started. Neither has a full-run score in this snapshot.
