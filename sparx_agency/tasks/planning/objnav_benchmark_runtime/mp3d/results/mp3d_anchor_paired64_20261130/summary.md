# MP3D: anchored visual-frontier ablation

**Conclusion:** the new lifecycle removed >1.5 m commanded drift, but no clean profile beat the old baseline on SR or SPL. Both one-factor refinements recovered two net successes over ordinary A+B and nearly matched baseline SPL. Use the .08 gain profile as an opt-in candidate for a fresh holdout; it retained every ordinary A+B success on these starts. Do not select a new general default or combine the two refinements based on these 64 episodes alone.

[Per-episode pairs (320 runs)](episodes.csv) · [Metrics, confidence intervals, evidence probe and source identities](metrics.json)

## Primary comparison

| Arm | Successes / 64 | SR | SPL | Follow actions with >1.5 m commanded drift | >1.5 m extracted-seed drift | Weak first scores upgraded | VLM calls / 100 actions | Direction concordance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pristine baseline | 56 | .8750 | .4171 | 1,663 / 7,083 | 23.48% | 0 / 1,087 | 13.34 | .496 |
| A: anchored | 53 | .8281 | .4116 | 0 / 6,793 | 5.84% | 0 / 1,602 | 21.04 | .506 |
| A+B: anchored + upgrades | 52 | .8125 | .4032 | 0 / 7,217 | 9.19% | 185 / 1,659 | 22.86 | .515 |

A+B minus baseline: **one gained success, five lost**, ΔSR −6.25 percentage points (paired 95% interval −12.50 to 0.00), ΔSPL −.0139 (−.0660 to +.0368). Against A alone, B lost one success and ΔSPL was −.0085 (−.0161 to −.0023). All three had four unsuccessful STOPs; the additional failures were not explained by an increase in bad STOP count. All three completed without agent errors or recorded frontier service failures.

Anchoring eliminated stale *commanded* locations, not all changes in extraction geometry. Authentic new IDs also cost more: 2,440 anchor-only first scores vs 1,607 baseline requests. Of those 2,440 scores, 782 had at most two further actions until last presence. In A+B, 102/185 upgrades returned the identical number, 54 raised it and 29 lowered it. Only 84 upgraded IDs were subsequently followed. For 149 upgrades with a later comparable decision, substituting the new probability for the old at the *same* decision changed direction agreement by −.004 on average. Better geometric coverage was real, but did not reliably mean a better target-specific ranking. More frequent re-solving alone is not evidence of more effective exploration.

## Optimization trials

### Threshold experiment

On the eight pre-selected recorded paths (1,200 actions, **1,200/1,200 inventories matched**), lowering only the view-quality gain from .15 to .08 raised eligible upgrades from 16 to 30. Both profiles saw 275 initial scorings and 180 weak initial scores. Those are replay counts, not success measurements.

The subsequent **closed-loop** .08 arm reached 54/64, SR .8438 / SPL .4163, with 296 upgrades of 1,569 weak first scores; 23.35 calls/100 actions, zero commanded drift, extracted drift 594/6,904 (8.60%), direction concordance .518. Against ordinary A+B it gained two successes with none lost, ΔSR +3.13 pp (95% interval 0.00 to +7.81), ΔSPL +.0132 (−.0033 to +.0332). Against baseline it was still two successes down, with SPL essentially tied (Δ−.0007). In the matched update check, direction agreement improved by just .007 across 229 assessable updates. The lower threshold helped on this sample, not proof it will generalize.

The two gain-.08 recoveries relative to ordinary A+B were `QUCTc6BB5sX/000084` (stool) and `TbHJrupSAjP/000197` (sink).

### RPT* probability-weighting experiment

The routing-only 0.10 floor reached **54/64, SR .8438 / SPL .4163**. It had 170 upgrades of 1,633 weak first scores, 23.28 requests/100 actions, zero commanded drift, 500/7,006 extracted seeds drifting >1.5 m (7.14%), and direction concordance .512. Against ordinary A+B it gained four successes and lost two (ΔSR +3.13 pp, interval −3.13 to +10.94; ΔSPL +.0131, interval −.0224 to +.0475). Compared directly with gain-.08, two starts changed each way and SPL differed by only .00004. Both refinements remained two net successes below baseline. No arm had an agent error or frontier service failure.

These are different interventions: the lower threshold admitted more photographs, while the routing transform never changed a raw answer. The standard A+B upgrades improved submitted geometric quality by .200 on average, yet moved the target-direction comparison little. The two refinements' near-identical aggregate outcomes are not evidence that combining them would improve performance. An independent episode set, with both profiles and the pristine baseline pinned in advance, is the next useful comparison.

## Protocol and controls

**Population:** 64 fixed validation starts, eight per eligible flat-house scene. Starts must be on a navigable storey, the nearest published goal on that storey, shortest-path rise/drop and goal height difference ≤0.2 m, starting geodesic distance ≥3 m. Seed 17 draws one episode from each scene-specific distance octile before observing outcomes. This subset is not the full validation split.

**Controls:** actual closed-loop Habitat-Sim MP3D v1, 500 actions, native STOP and SPL scoring, start validation. Visual `rpt` with Qwen2.5-VL 7B, dedicated Ollama 0.40.18, no answer replay, GT target/stair perception and masks. These are non-publishable perception upper bounds. Baseline is pristine `3b3e315a`; both candidates use the same frozen source and differ only in the lifecycle profile. No text LLM, room priors or GT directions in the policy.

**Artifacts:** `runs/mp3d_anchor_paired64_final_20261130/` holds the primary and gain-.08 arms; `runs/mp3d_anchor_paired64_routefloor_20261130/` adds the independently frozen routing arm and all five-arm comparisons. Each has `experiment.json` (source hashes and IDs), per-arm per-scene `run.json`, `episodes.jsonl`, step/map recordings and computed metrics. Only the completed, unchanged baseline is shared with the earlier pilot. The pilot's partial candidate rows are excluded.

**Definitions:** drift is measured on actions that actually command a frontier ID, relative to its first-scored location, not the robot's distance to goal. Report both the commanded waypoint and the independently extracted cluster seed. Calls include attempts, normalized by all actions. An upgrade is a successful replacement using better geometric evidence, including when the raw probability stays the same. Weak first views have quality <0.35 or through-fraction <0.10. Baseline quality is reconstructed from the submitted frames and matched same-step inventory, not inferred from VLM probabilities.

**Direction alignment:** for a visual-follow action with ≥2 scored unvisited nodes, project the bearing to each candidate onto the first horizontal segment of the shortest path to the nearest published goal viewpoint on the recomputed agent navmesh. Report the average per-decision pairwise concordance with VLM probabilities (ties in probability = half credit; tied directions excluded). This compares probability ranking with a local oracle direction, not calibrated likelihood or object visibility. Privileged geometry is read by post-processing only.

**Uncertainty:** 10,000 episode-paired bootstrap draws, resampling within each of the eight scenes. A success flip is counted against the exact same start and target. These intervals describe the sampled starts, not independent replications across unseen scenes or model seeds.

**Refinement rule (set before A+B finished):** if A+B does not have positive lower paired confidence limits against baseline on **both** SR and SPL, test whether the 0.15 quality gain is leaving useful weak views locked. First compare 0.15 vs 0.08 on the lexicographically first fixed anchor-only recording of each scene, without inference. If this admits additional upgrades without changing node births/initial scores, run `policy_frontier_gain_008.json` on all 64 starts. No other threshold, cap, solver cost, detector or prompt changes. This fourth comparison is exploratory, not an independent holdout.

**Second mechanism, chosen from the primary results, before either tuning result:** 2,074/2,549 first probabilities in A+B were 0.01, 0.05 or 0.10. Raw direction concordance was 0.515 and 59% of candidate pairs tied. Poorly discriminating probabilities can nevertheless cause large changes in expected search cost. Test a separate routing-only transform `p_route = 0.10 + 0.90 p_raw` on the same starts (default evidence gain still 0.15). For 0.10 vs 0.01 the probability ratio becomes 1.74 instead of 10. Only *scored* candidates enter the transform. The raw probabilities, their ranks, rebidding rule and anchored lifecycle are untouched. This is a fixed sensitivity test, not a calibration fitted to evaluator directions.



