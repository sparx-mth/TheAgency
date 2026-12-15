# Selecting and measuring the existing local rules

`opening_visit`, `opening_view` and `body_visit` were added in `4d5e28b3`. They are the only **local** names in [the partition registry](../../../sparx_agency/core/planning/exploration/frontier_partitions/__init__.py). The [three proposals](SUMMARY.md#three-proposed-alternatives-not-configuration-values) are designs, not additional switches. The [published rules and baseline](../zson-frontier-partitions-20261208/INTEGRATION.md) are unchanged.

For the HM3D or MP3D visual `rpt` benchmark's `--policy-config`, change only the nested selector in the existing JSON. A minimal file is:

```json
{"frontier_lifecycle": {"partition": "opening_visit"}}
```

Omission means `baseline`. Local rules work with anchored `anchor`, `upgrade` and `three_view`, not the moving IDs of `legacy`. Do not change lifecycle, view cap, detector, scorer or route settings when comparing partitions. Selecting `opening_view` does **not** select a one-image scorer, nor does `opening_visit` promise three useful images. The [visual lifecycle](../../../sparx_agency/core/planning/object_search/frontier_views/README.md) governs that independently.

## Reproduce the two maps-only examples

Use the repository root and the Python environment for the benchmark tools. Set `RUNS` to the directory containing the existing campaigns below. Each input is one episode directory with its map journal and step log; the recordings themselves are not part of this change.

```bash
tool=sparx_agency.tasks.planning.objnav_benchmark_runtime
hm="$RUNS/hm3d_v1_gt_3b_vs_14b_smoke/stage1_3b/00800-TEEsavR23oF/recordings/d6a925c60b5b"
mp="$RUNS/mp3d_anchor_paired64_final_20261130/anchor/2azQ1b91cZZ/recordings/13e794ada63b"
for recording in "$hm" "$mp"; do
    python -m "$tool.frontier_partition_survey" "$recording" \
        --partitions baseline opening_visit opening_view body_visit --every 20 --no-replay
done
```

The [survey](../../../sparx_agency/tasks/planning/objnav_benchmark_runtime/frontier_partition_survey.py) takes every twentieth **log row**, starting at the first, skipping empty frontier masks. It reuses that snapshot for all rules. [Measures](../../../sparx_agency/tasks/planning/objnav_benchmark_runtime/frontier_partition_measures.py) count baseline **nodes** and qualified local **groups**, before any image-based scoring:

- **Assigned** divides assigned cell-occurrences by raw frontier cell-occurrences across the sampled snapshots. Loss is broken out as left out by the kernel, no reachable member, stranded despite a reachable member, or under the baseline node floor. It is not unique floor area mapped.
- **Redundant** divides flagged groups by all surviving groups. A group is flagged if more than half of the unknown cells along its outward rays (one ray per member, up to 5 m, no lateral dilation) also lie on rays from other groups. Opposing directions can overlap. The separate `facing` column measures *axis* agreement (doubled angles), not signed bearing.
- **Optional route replay:** omit `--no-replay` for anchored, score-once ID and geometric call-opportunity counts on **all** recorded actions. A repeated first image window means box IoU at least 0.5 in the *same* frame. This misses repeats from other frames. Replay neither asks the VLM nor changes the trajectory, and can be much slower than the map survey.

Without any recordings, the [survey fixture](../../../sparx_agency/tasks/planning/objnav_benchmark_runtime/tests/test_frontier_partition_survey.py) draws a room with an opening that appears behind the camera. Across 11 actions, all four rules assign every frontier cell; only two of four anchored IDs have a scoring opportunity. This is the difference between preserving a frontier and actually showing it. To check the local kernels' pinned memberships separately, run `python -m sparx_agency.tasks.planning.objnav_benchmark_runtime.check_local_frontier_partitions` (NumPy and SciPy; no simulator or inference service).

**When switching machines:** the benchmark interpreter (Python 3.9.23, NumPy 1.26.4, SciPy 1.13.1) reproduced all three pinned digests on 60 seeded maps at two resolutions. The workstation environment (Python 3.12.3, NumPy 1.26.4, SciPy 1.17.0) gave the same group counts but different ordered cell digests for `opening_view` and `body_visit`. The two environments agreed on every value in the summary table; that does not establish identical memberships on other maps. Use the digest-verified interpreter for comparisons rather than changing the pins.
