# 058 — Full MP3D ObjectNav validation: ASCENT and PIGEON

- [x] Pin the simulator code (`e226a1d5`), integrated `ascent` and `pigeon` presets, Qwen3-VL-8B Instruct, seed 17, and all 2,195 official starts in 11 scenes. No pilot scores, answer replay, videos, subset limits, or validation-time policy tuning.
- [x] Locate the historical **Ideal GT** Qwen3-VL-8B arm: `feat/objnav-vlm-frontiers-nadav`, result archive `2416841e`, `objnav_benchmark_runtime/results/zson_weekend_20261203/{results.json,episodes.csv}`. It uses a 4,096-token context and oracle semantics; the detector arms use 8,192 tokens and measured perception/closing. Do not treat GT as a third detector.
- [ ] Verify every ASCENT episode and checkpoint before admitting PIGEON.
- [ ] Verify every PIGEON episode and checkpoint on exactly the same published identities.
- [ ] Publish all paired scores, failures, metrics and comparison only after both audits pass.

Raw logs, resource samples, start validation, evaluator diagnostics, per-step decisions, trajectories, maps and fsynced score journals stay under `runs/mp3d_paper_val2195_qwen3vl8b/` in the primary workspace. `status.json` is live progress, not a result; `complete.json` denotes publication. Restarting repeats an interrupted episode, not committed episodes. The results branch is `exp/mp3d-paper-val2195`.

## Operation

The enabled, lingering user service `mp3d-paper-val2195.service` started ASCENT at 13:26 UTC on December 8, 2026. A private Ollama 0.40.18 with two image slots, one detector on CUDA, one CPU MobileSAM, and up to six Habitat workers share the workstation; the ordinary Ollama service is not used. Each arm has 112 disjoint shards; only primary shard journals count. A worker starts only under the VRAM gate and the live worker cap. Service memory is bounded separately. Automatic restart reuses the saved GPU plan and fsynced episode IDs. A torn last journal append is preserved separately before retry.

Inspect `systemctl --user status mp3d-paper-val2195.service` or the run's `status.json`, `supervisor.log`, `<arm>/utilization.csv` and `support/<arm>/attempt-*/launcher.log`. A completed report and paired CSV are copied to the run root as well as committed locally. No push, main-branch change, or full-split claim based on a subset.
