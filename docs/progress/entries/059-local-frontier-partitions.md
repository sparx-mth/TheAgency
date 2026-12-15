# 059 - One probability per opening: a three-image review rubric

For a household ObjectNav recording, show the inspector up to **three distinct, marked full frames**. Ask for the likelihood of the category *beyond the marked boundary*, not whether the object is already visible somewhere in the picture. The number belongs to the opening, not to each photo. This is the decision the [local partitions and proposed alternatives](../../papers/local-frontier-partitions-20261208/SUMMARY.md) should support.

| What the inspector sees | Expected grouping |
|---|---|
| Three offset glimpses through the same kitchen doorway; the marks point at the same part of the kitchen. | One question. Keep the overview and the view that adds the obscured side, not three near-identical exposures. |
| Two similar doors in one hallway photograph; a jamb and wall separate them. | Two questions, even if they reuse the same photograph. A chair beyond the left door says nothing about the right. |
| The two sides of an island border the same unknown patch but reveal different alcoves. | Overlapping evidence, not interchangeable directions. Preserve both unless one marked set represents both without hiding either alcove. |
| A small side opening is poorly photographed; the long wall beside it has many good frames. | Keep the side opening separately accounted for. Fewer than three useful views is fine; no usable view means pending, not probability zero. |

**How to compare partitions.** On the same held-out snapshots, have an inspector mark distinct plausible openings on the observed map, including small ones, before looking at method names. Match each opening to the questions that represent it. Report openings with no match (misses), questions that force one answer for two different openings (false merges), and extra questions about the same area **and** direction (duplicates). Give a narrow doorway one vote, just like a long wall. Show the marked panels blind and record whether a second inspector can identify the intended opening, or has to abstain. A high cell-assignment rate alone cannot pass this check.

Choose the method with fewer duplicate questions or panels **at equal or better opening recall and panel interpretability**. Keep the scorer, category and image budget fixed. To assess the probabilities, label whether the category was present in the marked region using independent hindsight **only for evaluation**. On labelled cases report the mean squared probability error (Brier score) and report the fraction left unlabelled; unobserved outcomes are unknown, not negatives. Fixed-route [map measurements](../../papers/local-frontier-partitions-20261208/INTEGRATION.md) do not measure those probabilities or how much of a house a different route would eventually map.
