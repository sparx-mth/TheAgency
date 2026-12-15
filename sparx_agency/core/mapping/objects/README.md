# Observed object geometry and landmarks

ROS-free geometry and persistent object bookkeeping, shared by the scene-graph
runtime and simulator adapters. Inputs are predictions and measured geometry,
not privileged scene annotations.

- `ascent_cloud.py`: recent measured points of **one** MP3D candidate, including the source frame, box and XYZ point behind its terminal range. Floor association, view freshness and verification belong to the closing, not to this geometry class.
- `geometry.py`: camera-intrinsic box transforms, robust box depth and world
  projection. Camera optical and body/world frame conventions are documented
  there; do not substitute unrotated image coordinates. `robust_mask_depth`
  is the box read's mask-aware counterpart: the same low percentile, taken
  over the pixels a segmenter attributes to the object (bounded by the box),
  so an occluder standing inside the box cannot carry the read.
- `landmarks.py`: `ObjectLandmarkMap` with per-class radius association and an
  observation-confirmation threshold. Existing defaults retain the original
  first-in-radius behavior. `nearest_match=True` chooses the closest eligible
  same-class landmark instead; it does not merge different semantic classes.
- `class_votes=True` turns association positional: an observation on an
  existing landmark's footprint (centroid within the dedupe radius, or
  footprint discs with `disc_iou` ≥ `footprint_iou`, default 0.15 ≈ equal
  discs up to 1.25 radii apart) is folded into it *as a vote for its class*.
  `ObjectLandmark.votes` is the per-class tally; `class_name` is the plurality
  (a tie keeps the current class), relabels are listed in `map.relabels`, and
  `confirmed()` needs the leader to hold `min_observations` votes and beat the
  runner-up. `observe(..., radius_m=...)` carries the measured footprint
  half-extent; `matches()`/`match()` expose the association so a caller with
  information this 2-D map lacks (object height) can pick the landmark and
  pass it back as `observe(..., landmark=...)`.
- `observe(..., frame_id=step)` counts at most one observation for a landmark
  in that frame. Repeated prompt boxes must not manufacture confirmation.
  Omitting `frame_id` preserves the old behavior. Create/reset the map per
  episode or identity domain so frame ids cannot collide across episodes.

Alias normalization and overlap suppression belong before association, at the
runtime's detector-vocabulary boundary. They must not use fuzzy target matching
or turn distinct object classes into equivalent navigation goals.

The object-search method's policy-free pieces live here too (they import
nothing from `core/planning`; the method imports them):

- `ascent_cloud.py`: stores one floor's confirmed points and provisional mask groups,
  returns separate steering and terminal ranges, and remembers the exact rejected XY cells.
  The half-range cone is applied after inserting all current masks, not just to older groups.
  Nearest-point selection scans the stored groups without concatenating the map on every step.
  It does not own detection, verification, STOP, or motion planning.
- `detection_dedup.py`: that alias/overlap suppression -- `deduplicate_detections`
  folds `couch -> sofa`, `tv -> television` and drops a box that overlaps a
  kept box of the same class by half (any class by 0.9). Works on any record
  with `cls`, `conf`, `xyxy`.
- `target_evidence.py`: `TargetEvidence`, multi-view support for one associated
  landmark -- repeated sightings from separated viewpoints, a bounded
  verification turn budget, a rejection cooldown. Fallible evidence that may
  guide an approach, never a STOP by itself.
- `box_extent.py`: `clipped_box` (a sliver at the frame's edge vs. a big object
  filling the view vs. the camera's own floor cut) and `footprint_radius_m`
  (half the box's width at its depth, clamped to indoor furniture).
- `box_occluder.py`: `occluder_in_front` -- a second surface spanning the whole
  box behind a nearer one that covers less of it and leaves its top band alone
  (a seat back in front of a television), found from the depth alone, and the
  depth band the coherence test shares.
- `support_surface.py`: whether a box of another class is the surface the
  target stands on (exact class membership, strict geometry under the
  target's footprint).

Tests: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest
sparx_agency/core/mapping/objects/tests -q`.

