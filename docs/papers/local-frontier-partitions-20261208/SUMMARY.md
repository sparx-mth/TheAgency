# Which frontiers can share one visual question?

Two fragments should share one probability when their marked pictures ask about **the same place in the same direction**: for example, "is there a chair beyond *this* opening into the dining area?" Two doors in the same photograph can have different answers. So can two views with the same compass bearing, one into a hall and the other into a closet.

**Recommendation:** use `opening_visit` as the map-only reference, not as a new default. For the next offline comparison, merge fragments that face into the **same bounded patch of unknown**, veto merges across distinct entrances, then require that **at most three marked images still explain every part**. If the evidence is missing, keep the frontier; do not turn "not photographed" into "not interesting." The objective is fewer questions **at matched coverage of distinct openings**, not the fewest clusters.

## What the Task 2 checkpoint already offers

The common input is the observed floor's reachable free-side boundary, four-adjacent to unsettled unknown. The [local rules](../../../sparx_agency/core/planning/exploration/frontier_partitions/openings.py) see masks and resolution, **not** pictures, camera poses or object categories. They return disjoint cell groups. The inventory separately qualifies a standing cell; the anchored registry does not re-merge the surviving local groups by centroid distance. For `baseline`, the comparison unit is the final node *after* its side split and nearby-seed merge, not a raw connected component.

| Selectable rule | How it forms a question | Where it helps | What it can get wrong |
|---|---|---|---|
| `opening_visit` | Link boundary cells within 0.6 m if the segment crosses no mapped obstacle. A thin strip of floor or unknown can thus have two edges but one opening. Cut long groups into even slabs along their long axis; cut again if a slab does not fit a 5 m frame. | A broken threshold or the two edges of floor glimpsed through one doorway. Keeps both edges without asking twice. | A 5 m depth range does not mean that one goal or even three pictures show everything around a bend. It does not check facing agreement. |
| `opening_view` | Same links and cuts, but a 3 m frame: roughly the usable image width at 2 m for the benchmark camera. **Only the scale changes.** | Long boundaries seen close up. On a drawn 4.8 m opening with the middle impassable, the visit rule strands all 48 cells; the view rule represents all 48 with two groups. | A broad, well-photographed opening can become several nearly identical questions. Actual framing depends on pose, not metres alone. |
| `body_visit` | Same 5 m cut as `opening_visit`, plus links when a ray along a smoothed outward normal, or 20 degrees either side, meets another frontier across unknown within 5 m. One successful direction suffices. | Opposing flanks of a furniture shadow: different places to stand can border one small unseen pocket. | Two entrances to the same pocket can show different sides of it. One standing cell and one answer can hide a useful alternative. No wall in the **observed** map is not proof of clear sight in the unknown. |

The local floor is a **count** (five linked cells at 0.1 m), not proof of an opening's width. After cutting, a small fragment folds into its best-linked surviving neighbour along the boundary or is left out. This can widen a final group beyond the nominal frame. [Hand-drawn membership cases](../../../sparx_agency/core/planning/exploration/tests/test_local_frontier_partitions.py) distinguish a thin sliver (join) from a wall between two nearby openings (split). Merely moving a geometric cut to a nearby corner was tried before: the [cut implementation](../../../sparx_agency/core/planning/exploration/frontier_partitions/frame_cut.py) records a change in facing agreement of less than 0.01 and worse cell-to-goal distances.

## Three proposed alternatives (not configuration values)

Start with short, non-overlapping boundary patches on one storey. Break a patch when its free-to-unknown facing changes substantially; a cell with cancelling normals is ambiguous, not a match to every direction. Keep the original cells, including small residuals left out by a seed rule. Account for each patch once: assigned to a question, excluded for a recorded reason, or pending more map or image evidence. Reconsider a persistent residual rather than dropping a small doorway or asking about every one-frame speck. A rejected merge leaves two candidates, not zero.

### 1. Merge by overlap **in front** of the edge

For each patch, cast short rays from its members **toward** unknown. End a ray at the first known cell, map edge or range limit. Store the touched map tiles, giving near tiles more weight than distant ones; these are places the opening *might reveal*, not observed free space. Compare only patches that touch a common tile. Require compatible **signed** outward bearings, no separating mapped wall, and substantial overlap **in both directions**. For example, try bearings within 30 degrees and at least 60% of *each* patch's ray weight on shared tiles; these are trial values, not measured cutoffs.

Start with the strongest pair. Admit another patch only if it passes against **every** member patch: if A overlaps B and B overlaps C, A and C may still look into different alcoves. A small adjoining doorway that adds a unique sector stays separate. Unlike `body_visit`, this looks for fragments facing the **same way into the same area**, not opposite flanks that can see each other. It needs no photographs and suits ragged depth edges. It is conservative where normals are noisy; widening the rays until everything in an unknown room overlaps defeats the test.

### 2. Partition by **which entrance and which side** the patch describes

On the **observed free floor**, compute distance to obstacles. Wide local maxima seed areas of open floor; where two growing areas meet at a narrow passage between mapped jambs, mark a candidate doorway. Associate a boundary patch with its nearby doorway **and outward side**. Within one such label, join patches that border the same outward sector; keep different doors or divergent sectors separate. A doorway label is not a label for an entire inferred room. If the passage is ambiguous or has no observed jambs, retain the map-only groups rather than treating all unlabelled patches as one.

This protects a small side-room entrance even if it is centimetres from a larger front and occupies few pixels. It also distinguishes two ways in that are close through a wall but far apart on known floor. It shines in a corridor lined with doors; in an open-plan room there may be no useful bottleneck, and chairs can create false ones. Require support across map updates before making a narrow passage a hard separator. Two entrances that may share an unseen room can be flagged as related **without erasing either entrance or copying its probability**.

### 3. Let the **three-image budget** decide where a group ends

The [current selector](../../../sparx_agency/core/planning/object_search/frontier_views/selection.py) chooses frames **after** it is given a group. Instead, test a proposed union of nearby, direction-compatible patches *before* accepting it. Use eligible, same-storey frames captured by the decision, respecting the existing frame cutoff. For each frame `f` and cell `c`, reuse the geometric quality `q(f,c)`: range, projection inside the image, occlusion and whether it looks **through** the edge rather than merely at it. In a shared frame, check whether the projected patches overlap or sit inside the same mapped doorway; do not draw one large box around two disjoint doors and call it a match. Across frames, compare the map regions they show, not boxes in unrelated pixel coordinates.

For patch `p` and distinct frames `S`, let `Q(p,S) = mean over c in p of max over f in S of q(f,c)`. Select a clear overview first; add the pose that most improves the least-represented patch, then a third only if it supplies missing evidence. Compare **each patch's** result with what it gets from up to three views on its own. For a first trial, require that each clears the usual usability gate and retains at least 80% of its separate coverage. A good mean over a long wall cannot compensate for a hidden side door. If the fourth complementary picture is needed, keep separate questions. If a patch has **no** eligible picture even on its own, keep it pending; no invented probability and no padding the triplet with duplicate frames.

This directly tests what a human or VLM can judge. It helps when fixed metre cuts oversplit a well-framed opening or undersplit an L-shaped one. It costs more and depends on which views have been recorded: shortlist pairs by map overlap and cache frame-to-patch qualities. A greedy failure is a conservative reason not to merge, not proof that no better triplet exists. Start in **fixed-route replay**: unlike the first rule, this is not a drop-in mask kernel.

## What the recorded maps say

Two **illustrative recordings**, 25 nonempty snapshots each, sampled every 20 actions. For each rule the table counts surviving questions per snapshot, the share of raw frontier cells assigned to them, and the share of questions whose outward rays mostly overlap other questions' rays. [Exact inputs, commands and denominators](INTEGRATION.md). These are not VLM calls or house-completion rates.

| Dataset / recording | Rule | Questions / snapshot | Cells assigned | Ray-overlap redundancy |
|---|---|---:|---:|---:|
| HM3D `d6a925c60b5b` | `baseline` | 3.12 | 54.0% | 5.1% |
| | `opening_visit` | 3.52 | 61.0% | 4.5% |
| | `opening_view` | 4.16 | 47.5% | 1.0% |
| | `body_visit` | 2.84 | 50.4% | 0.0% |
| MP3D `13e794ada63b` | `baseline` | 11.56 | 78.3% | 11.8% |
| | `opening_visit` | 12.36 | 93.0% | 5.2% |
| | `opening_view` | 20.64 | 88.2% | 8.1% |
| | `body_visit` | 9.48 | 91.2% | 0.0% |

On the MP3D example, cutting every group to a view adds **8.28 questions per snapshot** over `opening_visit` yet assigns *less* frontier after goal qualification. Conversely, `body_visit` eliminates measured ray redundancy on both examples but assigns less frontier than `opening_visit` on both. Its join and the redundancy measure use related rays: zero is **not** independent evidence that a person sees no duplicate questions. The [earlier measurement note](../../../LESSONS.md#2026-12-08--a-measure-of-two-clusters-about-the-same-place-that-counted-every-cut-as-a-duplicate) explains why growing unknown in every direction falsely counted neighbouring cuts along a straight wall as duplicates. These trade-offs motivate the three tests above rather than a blanket change of scale.

The [three-image review rubric](../../progress/entries/059-local-frontier-partitions.md) describes how to decide between the proposals without rewarding a method for simply dropping difficult openings. None of the three proposals has been run as a policy; no change to the default or claim about navigation success follows from this sample.
