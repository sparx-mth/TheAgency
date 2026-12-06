# 054 – Full stable ZSON validation

**Policy branch:** `feat/objnav-vlm-frontiers-nadav` at `681f3956`

**Status:** in progress (3/8 full runs verified as of 2026-12-06)

**Roadmap item:** [Full stable ZSON validation](../ROADMAP.md#now)

## Goal
Run eight fresh full v1 validation arms, with one active model and dataset at a time. Compare the repository's default visual `rpt` policy (anchor scoring, Rigid commitment) under its established Ideal GT perception protocol. These are diagnostic results, not detector-based leaderboard scores.

## Why
The previous full comparison used an older policy and a historical 7B reference. Subset experiments cannot substitute for these full splits.

## Steps
- [x] Check the private weights, semantic datasets, machine headroom and stable default. Pin the source independently of the editor checkout.
- [x] Start the detached supervisor and verify real video-free episode checkpoints.
- [ ] Verify all 2,195 MP3D IDs per model before admitting HM3D.
- [ ] Verify all 2,000 HM3D IDs per model; retain the final eight-arm summary.

## Notes
- 2026-12-03: Qwen2.5-VL 7B → Qwen3-VL 8B Instruct → Gemma 4 12B IT QAT → Gemma 4 26B-A4B IT QAT, in each phase. Seed 17; official starts including failures; no historical rows or cross-arm answer replay. Primary metrics: SR and SPL. Output root: `runs/zson_weekend_20261203/`.
- 13:29 UTC: `zson-weekend-20261203.service` started the fresh MP3D 7B arm (112 shards). The two-slot image probe peaked at 7,504 MiB before renderers. The first verified checkpoint, `2azQ1b91cZZ/000000`, contains a 271-action STOP, score, trajectory, steps, map and evaluator diagnostics. Answer files contain real, episode-scoped image requests. No video.
- The run is enabled for user-manager startup with lingering. Subsequent admission uses settled samples, both host and service-group RAM headroom, a per-model VRAM ceiling and bounded VLM queue depth; see `admission.log` and the live `jobs` file. No worker was restarted to raise concurrency.
- Both primary journal layouts passed an interrupted-artifact plus torn-score resume test: only the missing ID ran again. 87 targeted tests passed; the 7 new checks also passed under the Habitat interpreter. `status.json` is live progress, not the final result. Only `complete.json` denotes eight verified arms.

## Verified results as of 2026-12-06

Each row covers exactly the same 2,195 official MP3D v1 val starts with Ideal GT perception. Agent errors remain in the denominator. There were no recorded VLM failures in these three arms.

| Model | Successes | SR | SPL | VLM calls | Agent errors |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-VL 7B | 1,446 | 65.88% | 0.3045 | 45,040 | 2 |
| Qwen3-VL 8B Instruct | 1,428 | 65.06% | 0.3047 | 45,142 | 1 |
| Gemma 4 12B IT QAT | 1,433 | 65.28% | 0.3070 | 45,511 | 0 |

Gemma 4 26B-A4B stopped at 1,413 unique committed starts on December 5 at 04:04 UTC. A host driver update, not a GPU OOM, made the loaded module and the NVML library disagree. On December 6 at 09:51 UTC the same detached arm resumed with its original GPU model digest, GPU rendering and source fingerprint. The service uses authenticated, process-local driver libraries until the host is rebooted. The exact-resume configuration checks were not relaxed. No final 26B or HM3D score is claimed.
