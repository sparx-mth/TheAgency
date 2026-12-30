# 058 — Published frontier partitions for visual ObjectNav

- **Branch:** `feat/zson-frontier-clustering-review-nadav`
- **Status:** done
- **Roadmap:** [ObjectNav frontier partitions](../ROADMAP.md)

## Goal

Identify which HM3D **and** MP3D ObjectNav systems actually group frontiers, and make their reproducible assignment kernels available on the same observed frontiers. A different set of candidate images is expected; a different camera, scorer, detector or planner is not.

## Steps

- [x] Screen primary papers and trace candidate rules into pinned author releases, including negative findings and reuse terms.
- [x] Isolate the existing partition, expose verified alternatives to the visual benchmark and preserve the default.
- [x] Verify membership, reachability, ID handling and replay with CPU fixtures; record the source and adapter boundaries.

New locally designed methods and paired navigation experiments are separate milestones. No improvement in navigation performance is claimed by this entry.

## Result

- [Literature decisions](../../papers/zson-frontier-partitions-20261208/SUMMARY.md) and [implementation, source pins and reproduction instructions](../../papers/zson-frontier-partitions-20261208/INTEGRATION.md). Four alternatives, not one duplicate arm per paper using the same dependency.
- 499 CPU tests passed across exploration, frontier views, benchmark frontier tools, method configuration and evaluation locks. One optional external-recording replay skipped (no recording path supplied); synthetic replay ran. Both dataset factories and all five kernels in the actual Habitat worker were exercised without a simulator or inference service.
- The offline pinned-source check passed (256 masks each for VLFM and CogNav, 256 PCA components); the Open3D DBSCAN reference test passed. The [contour-order lesson](../../../LESSONS.md#2026-12-08--the-same-contour-pixels-can-produce-different-frontier-memberships) records why checking counts alone missed a bug.
