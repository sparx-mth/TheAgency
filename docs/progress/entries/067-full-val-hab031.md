# 067 — Full official val at fb0536f3 on Habitat 0.3.1

**Branch:** `exp/beat-ascent-150ep-loop` · **Status:** blocked (Habitat 0.3.1 navmesh)

## Goal
Run entry 066's focused method (`--focused-retry --agreement sink`, fb0536f3) on the full
official val splits, MP3D (2,195 starts) and HM3D, under habitat-sim/lab 0.3.1, and beat ASCENT
on MP3D (≥ 977 successes and ≥ 0.155 SPL).

## Steps
- [x] Freeze a detached snapshot of fb0536f3 outside the repo; verify `ascent_nav` is sim/lab 0.3.1.
- [x] Two-episode MP3D smoke on 0.3.1.
- [x] HM3D smoke on 0.3.1.
- [ ] Full MP3D split — refused by preflight on every shard.
- [ ] Full HM3D split — refused by preflight.

## Result (2026-12-24)
Habitat 0.3.1 cannot score the official splits at fb0536f3. `VALIDATE_STARTS` recomputes each
start's geodesic distance to the goal and compares it with the episode's published value:

| Dataset | Shards checked | Starts checked | Within 1 mm | Median off | Worst off |
|---|---:|---:|---:|---|---|
| [MP3D](../evidence/067-full-val-hab031/mp3d_full/preflight.csv) | 21 | 402 | 3 | 0.06–0.26 m | 10.1 m |
| [HM3D](../evidence/067-full-val-hab031/hm3d_smoke/preflight.txt) | 1 | 2 | 0 | 0.513 m | 0.513 m |

That distance is SPL's shortest-path length, so every SPL would be wrong. Scene `oLBMNvg9in8` also
lost 8 episodes with no reachable goal view point. The check was not bypassed
(`--allow-geodesic-mismatch`), and no fallback to 0.2.4 was taken.

The [MP3D smoke](../evidence/067-full-val-hab031/mp3d_smoke/campaign_summary.json) passed
(1/2, SPL 0.178, no agent errors), but its two starts were not geodesic-checked, so it proves the
stack runs on 0.3.1, not that it scores correctly.

HM3D also cannot run the 066 method: fb0536f3's HM3D preflight refuses ascent perception, so the
kit falls back to HM3D's committed YOLO-World defaults there.

## Deviations from 066's environment
The [receipts](../evidence/067-full-val-hab031/mp3d_full/receipt_attempt1.json) record them:
Ollama 0.40.16 (host) instead of the pinned 0.40.18; the detector env `ascent_detector` is a clone
of `gdino_official` (torch 2.14 / cu130) plus D-FINE's pip requirements; GroundingDINO runs without
its compiled CUDA op. Weights, BERT bundle and the Qwen3-VL 8B manifest match the 066 hashes.

## Kit
[`scripts/full_val_hab031/`](../../../scripts/full_val_hab031/): `driver.py` (resumable,
up to 6 attempts per dataset), `publish.py` (summarize, commit and push evidence to `exp/beat-ascent-150ep-loop`
from its own clone), `weekend.sh` (detached orchestrator; MP3D only). To rerun on 0.2.4, point
`HABITAT_031` and its version check at `objnav-habitat`; at five workers expect ~25–35 h for MP3D.
