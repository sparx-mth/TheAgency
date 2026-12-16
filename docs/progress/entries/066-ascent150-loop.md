# 066 — ASCENT CSV150 loop

**Branch:** `exp/beat-ascent-150ep-loop` · **Status:** in progress

## Goal
Exceed 63 successes AND mean SPL 0.16339333333333333 in one complete pruning-OFF arm.

## Steps
- [x] Inspect hardware, prior campaigns and CSV identity.
- [x] Validate all 150 CSV targets against the release (11 scenes).
- [ ] Run fresh control.
- [ ] Audit failures and compare all 150 pairs.
- [ ] If needed, test targeted corrections in separate fresh arms until both improve over ASCENT.

## Notes
Only 28 IDs overlap entry 064. Never mix arms or expose reference scores to the policy.
This is a development panel, not held-out validation. Raw outputs: `runs/beat_ascent150_20261216/`.

