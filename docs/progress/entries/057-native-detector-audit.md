# 057 — Native MP3D target detector audit

- [x] Compare upstream selections, service identities, checkpoint bytes and the 26 original shard manifests.
- [x] Separate explicit reference scales from larger, non-reference alternatives; preserve the original scores.
- [ ] Pin native inference code, checkpoints and model runtimes; test RGB, box and mask contracts.
- [ ] Run both native arms on the same 50 frozen starts with the same Qwen3-VL-8B and planner.
- [ ] Validate manifests and report actual scores, failures and limitations separately from Step 4.

Scope: MP3D simulator target perception only. No change to frontier selection, RPT*, Hybrid A*, or the Qwen verifier. Vintage upstream code and weights are external runtime dependencies, not vendored into the repository.
