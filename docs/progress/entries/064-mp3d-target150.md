# 064 — MP3D ASCENT: 150 matched starts

**Branch:** `exp/mp3d-target150`

**Status:** in progress

**Roadmap item:** [Recovery attribution](../ROADMAP.md#now)

## Goal
Run the current policy first, then isolate individual changes, without running
the 698 or full split. Use one immutable selection and fresh outputs per arm.

## Why
The Dec 9 bundle gained 99 and lost 17 vs native-only, not 82 unopposed gains.
GT is an offline reference only. This is selected validation data, not held-out SR.

## Steps
- [x] Audit Git, original/GT, native, corrected, OFF, blocked ON and live trials.
- [x] Freeze 50 still failing, 50 recovered and 50 prior wins now lost; validate starts.
- [ ] Run `1f114e6f` with all current fixes first. No pruning or answer replay.
- [ ] Verify each change against an explicit matched control and execute serially.
- [ ] Report both directions, shared-win SPL, STOP type and failure transitions.

## Notes
2026-12-16: No saved 150-ID manifest found. Require a GT win throughout. Use
original losses that remained losses or became wins under both fixed698 and
the last complete OFF campaign; regressions are original detector wins lost in
OFF. No ON data in the selection. Preserve all earlier artifacts. Optional
acquisition experiments are not enabled in the current candidate.

`selection/ids.json` (selection digest `c03476d2b756`) covers all 11 scenes
and 21 categories. Pools: 519, 90, 108 respectively. Selection balances
categories then scene load, ties by seeded hash. Matched reset poses checked.
The original and OFF each win 50/150 by construction, but on disjoint groups;
SPL 12.52% and 13.21%. Native and fixed historically ran only the 100 losses.

## Result
Pending; use the primary journals and receipts in `runs/mp3d_target150_20261216`.
