# 066 — ASCENT CSV150 loop

**Branch:** `exp/beat-ascent-150ep-loop` · **Status:** complete

## Goal
Exceed 63 successes AND mean SPL 0.16339333333333333 in one complete pruning-OFF arm.

## Steps
- [x] Inspect hardware, prior campaigns and CSV identity.
- [x] Validate all 150 CSV targets against the release (11 scenes).
- [x] Run fresh control.
- [x] Audit failures and compare all 150 pairs.
- [x] Test targeted corrections in a fresh arm until both improve over ASCENT.

## Notes
Only 28 IDs overlap entry 064. Never mix arms or expose reference scores to the policy.
This is a development panel, not held-out validation. Raw outputs: `runs/beat_ascent150_20261216/`.

## Result (2026-12-16)
Use `scripts.run_mp3d_conversion` with [frozen IDs](../evidence/066-ascent150/ids.json),
validation, seed 17, native SAM, cognav_cc, five workers, live Qwen3-VL 8B and pruning OFF.
Score with `scripts.ascent150_report` against `ascent150_episodes.csv` (CSV precision).

| Arm | Successes | SR | SPL |
|---|---:|---:|---:|
| ASCENT CSV | 63 | 42% | 0.163393 |
| [Control](../evidence/066-ascent150/control.json) 23894123 | 63 | 42% | 0.147688 |
| [Focused](../evidence/066-ascent150/focused.json) fb0536f3 | 72 | 48% | 0.171382 |

Control: 46 budget losses and 38 unsuccessful target stops. Many budget failures never
admitted geometry. Use `--focused-retry --agreement sink` to retry missed counter, shower
and drawer queries and corroborate weak sink boxes. No threshold or scoring change.
Focused: 31 budget losses but 45 unsuccessful target stops. Against ASCENT: 27 gains,
18 losses. Against control: 9 gains, no lost successes; 3 gains outside changed classes
(chair, fireplace, table). Live run variation and bundled changes prevent causal attribution.
Both runs passed native trace checks and matched resets; 118 focused tests passed.

