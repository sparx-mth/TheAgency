# Phase 1 — Offline Failure Triage & SOTA Parity (CPU-only)

### HM3D v1 Val Baselines (incl. ASCENT & Ideal GT)

| Method | SR | SPL | Detector / Notes |
|---|---:|---:|---|
| ZSON | 25.5% | 12.6% | not zero-shot; quoted by ApexNav from the originating paper; the success radius and stack behind it are those authors', and ApexNav does not state them |
| ESC | 39.2% | 22.3% | quoted by ApexNav from the originating paper; the success radius and stack behind it are those authors', and ApexNav does not state them |
| L3MVN | 50.4% | 23.1% | quoted by ApexNav from the originating paper; the success radius and stack behind it are those authors', and ApexNav does not state them |
| OpenFMNav | 54.9% | 24.4% | quoted by ApexNav from the originating paper; the success radius and stack behind it are those authors', and ApexNav does not state them |
| VLFM | 52.5% | 30.4% | ApexNav marks VLFM's zero-shot claim as disputed; quoted by ApexNav from the originating paper; the success radius and stack behind it are those authors', and ApexNav does not state them |
| VLFM* (shortest-path planner) | 50.9% | 23.6% | re-evaluated by ApexNav's authors under ApexNav's settings; success radius 0.2 m (habitat-lab's objectnav_hm3d uses 0.1 m) |
| TriHelper | 56.5% | 25.3% | quoted by ApexNav from the originating paper; the success radius and stack behind it are those authors', and ApexNav does not state them |
| SG-Nav (ApexNav's quote of SG-Nav-GPT) | 54.0% | 24.9% | quoted by ApexNav from the originating paper; the success radius and stack behind it are those authors', and ApexNav does not state them; the same figure appears below from its own paper |
| ApexNav | 59.6% | 33.0% | the paper's own result; success radius 0.2 m (habitat-lab's objectnav_hm3d uses 0.1 m) |
| ProcTHOR | 54.4% | 31.8% | trained on ObjectNav; success radius 0.1 m, habitat-lab 0.2.1 |
| ProcTHOR-ZS | 13.2% | 7.7% | success radius 0.1 m, habitat-lab 0.2.1 |
| L3MVN (SG-Nav's table) | 48.7% | 23.0% | same method, different number from ApexNav's 50.4/23.1; success radius 0.1 m, habitat-lab 0.2.1 |
| OpenFMNav (SG-Nav's table) | 52.5% | 24.1% | success radius 0.1 m, habitat-lab 0.2.1 |
| VLFM (SG-Nav's table) | 52.4% | 30.3% | success radius 0.1 m, habitat-lab 0.2.1 |
| SG-Nav-LLaMA | 53.9% | 24.8% | SoftSPL from arXiv:2410.08189v1, Table 2, p.8; success radius 0.1 m, habitat-lab 0.2.1 |
| SG-Nav-GPT | 54.0% | 24.9% | the paper's own result; success radius 0.1 m, habitat-lab 0.2.1 |
| VLFM (G-DINO + D-FINE, ASCENT's table) | 54.1% | 33.0% | detector ablation by ASCENT; G-DINO + D-FINE; single-floor; habitat-lab 0.3.1 |
| ASCENT (G-DINO + YOLOv7) | 60.9% | 29.6% | detector ablation; G-DINO + YOLOv7 + MobileSAM; success radius 0.1 m, habitat-lab 0.3.1, multi-floor enabled |
| ASCENT (G-DINO + D-FINE) | 65.4% | 33.5% | the paper's own result; G-DINO + D-FINE + MobileSAM + RedNet; success radius 0.1 m, habitat-lab 0.3.1, multi-floor enabled |
| VLFM (Ideal GT, ASCENT's table) | 62.4% | 40.0% | ideal ground-truth detector upper bound; NOT a publishable real-detector score |
| ASCENT (Ideal GT) | 70.3% | 41.0% | ideal ground-truth detector upper bound; success radius 0.1 m, habitat-lab 0.3.1, multi-floor enabled; NOT real-detector |

### MP3D v1 Val Baselines (incl. ASCENT & Ideal GT)

| Method | SR | SPL | Detector / Notes |
|---|---:|---:|---|
| SemExp | 36.0% | 14.4% | trained ObjectNav policy; not zero-shot; quoted by SG-Nav from the originating paper; the success radius and stack behind it are those authors' |
| PONI | 31.8% | 12.1% | trained ObjectNav policy; not zero-shot; quoted by SG-Nav from the originating paper; the success radius and stack behind it are those authors' |
| ZSON | 15.3% | 4.8% | unsupervised pretraining; not zero-shot; quoted by SG-Nav from the originating paper; the success radius and stack behind it are those authors' |
| CoW | 7.4% | 3.7% | zero-shot; quoted by SG-Nav from the originating paper; the success radius and stack behind it are those authors' |
| ESC | 28.7% | 14.2% | zero-shot; quoted by SG-Nav from the originating paper; the success radius and stack behind it are those authors' |
| L3MVN | 34.9% | 14.5% | zero-shot; quoted by SG-Nav from the originating paper; the success radius and stack behind it are those authors' |
| OpenFMNav | 37.2% | 15.7% | zero-shot; quoted by SG-Nav from the originating paper; the success radius and stack behind it are those authors' |
| VLFM (SG-Nav's table) | 36.2% | 15.9% | zero-shot; ApexNav prints 36.4/17.5 for the same method; quoted by SG-Nav from the originating paper; the success radius and stack behind it are those authors' |
| SG-Nav-LLaMA | 40.1% | 16.0% | the paper's own result; success radius 0.1 m, habitat-lab 0.2.1 |
| SG-Nav-GPT | 40.2% | 16.0% | the paper's own result; success radius 0.1 m, habitat-lab 0.2.1 |
| VLFM (ApexNav's table) | 36.4% | 17.5% | zero-shot; SG-Nav prints 36.2/15.9 for the same method; success radius 0.2 m (habitat-lab's objectnav_mp3d uses 0.1 m) |
| VLFM* (shortest-path planner) | 32.5% | 15.9% | PointNav module replaced by a shortest-path planner; success radius 0.2 m (habitat-lab's objectnav_mp3d uses 0.1 m) |
| ApexNav | 39.2% | 17.8% | the paper's own result; success radius 0.2 m (habitat-lab's objectnav_mp3d uses 0.1 m) |
| VLFM (G-DINO + D-FINE, ASCENT's table) | 37.5% | 17.8% | detector ablation by ASCENT; G-DINO + D-FINE; single-floor; habitat-lab 0.3.1 |
| ASCENT (G-DINO + YOLOv7) | 42.4% | 13.8% | detector ablation; G-DINO + YOLOv7 + MobileSAM; success radius 0.1 m, habitat-lab 0.3.1, multi-floor enabled |
| ASCENT (G-DINO + D-FINE) | 44.5% | 15.5% | the paper's own result; G-DINO + D-FINE + MobileSAM + RedNet; success radius 0.1 m, habitat-lab 0.3.1, multi-floor enabled |
| VLFM (Ideal GT, ASCENT's table) | 55.3% | 29.6% | ideal ground-truth detector upper bound; NOT a publishable real-detector score |
| ASCENT (Ideal GT) | 58.6% | 30.3% | ideal ground-truth detector upper bound; success radius 0.1 m, habitat-lab 0.3.1, multi-floor enabled; NOT real-detector |

## Existing Worktree Result Snapshots

- **HM3D / hm3d_v1_gt_3b_vs_14b_smoke_stage1_qwen2_5_3b-instruct**: episodes=20, SR=75.0%, SPL=48.7%, SoftSPL=48.9%, DTG=2.925787982624024
- **HM3D / hm3d_v1_gt_3b_vs_14b_smoke_stage2_qwen2_5_14b-instruct**: episodes=20, SR=80.0%, SPL=49.7%, SoftSPL=49.4%, DTG=3.139574844483286
- **HM3D / hm3d_v1_gt_3b_vs_14b_stage1_qwen2_5_3b-instruct**: episodes=2000, SR=71.4%, SPL=37.4%, SoftSPL=38.5%, DTG=3.10135793686923
- **HM3D / hm3d_v1_gt_3b_vs_14b_stage2_qwen2_5_14b-instruct**: episodes=2000, SR=71.2%, SPL=38.2%, SoftSPL=39.2%, DTG=3.214360210985673
- **MP3D / gt_rpt_pair_single_storey_v1_seed17/rpt**: episodes=180, SR=82.8%, SPL=37.7%, SoftSPL=40.0%, DTG=1.4020437530138425
- **MP3D / gt_rpt_pair_single_storey_v1_seed17/rpt_room_llm**: episodes=180, SR=81.1%, SPL=34.5%, SoftSPL=37.1%, DTG=1.8424195046277925
- **MP3D / mp3d_v1_gt_3b_vs_14b_stage1_qwen2_5_3b-instruct**: episodes=2195, SR=64.7%, SPL=29.6%, SoftSPL=32.2%, DTG=3.9676150834333117
- **MP3D / mp3d_v1_gt_3b_vs_14b_stage2_qwen2_5_14b-instruct**: episodes=2195, SR=65.1%, SPL=29.9%, SoftSPL=32.7%, DTG=3.874560698340721
- **MP3D / mp3d_v1_val_4090**: episodes=2195, SR=63.2%, SPL=29.6%, SoftSPL=32.1%, DTG=4.082317668801372

## Frontier VLM Paired-64 Excerpt (`boxed-frontier-v2`)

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
