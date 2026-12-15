# 057 — Native MP3D target detector audit

- [x] Compare upstream selections, service identities, checkpoint bytes and the 26 original shard manifests.
- [x] Separate explicit reference scales from larger, non-reference alternatives; preserve the original scores.
- [x] ASCENT detector weights: downloaded both documented GitHub releases, recorded their SHA-256s, and loaded them with the pinned native architectures. Offline CPU smoke: D-FINE and GroundingDINO each returned five cats on GroundingDINO's `cats.png` with the `cat` prompt. [Source links, hashes and setup](../../../sparx_agency/tasks/mapping/scene_graph/serve/README.md#ascents-mp3d-detector-pair). No historical result was rerun or relabeled.
- [ ] Pin native inference code, checkpoints and model runtimes; test RGB, box and mask contracts.
- [ ] Run both native arms on the same 50 frozen starts with the same Qwen3-VL-8B and planner.
- [ ] Validate manifests and report actual scores, failures and limitations separately from Step 4.

Scope: MP3D simulator target perception only. No change to frontier selection, RPT*, Hybrid A*, or the Qwen verifier. Vintage upstream code and weights are external runtime dependencies, not vendored into the repository.
