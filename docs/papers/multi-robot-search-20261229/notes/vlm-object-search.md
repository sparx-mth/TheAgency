# Semantic and VLM/LLM-Guided Object-Goal Navigation and Object Search (Single Agent)

Scope note: notes compiled 2026-12-29 from about 16 search/fetch calls. Numbers come from the primary papers where I could open them. Where they come from another paper's comparison table, that is said. Several 2026 arXiv preprints (IDs 26xx.xxxxx) are cited from their own tables and have not been checked independently. HM3D comes in two versions: v0.1 (Habitat 2022 ObjectNav, 2,000 val episodes) and v0.2 (Habitat 2023). Many papers write just "HM3D", so check the version before comparing numbers.

## Q1. Main approaches and benchmark results on HM3D / MP3D (SR, SPL)

### Takeaway
Zero-shot modular pipelines rose from about 25% SR on HM3D v0.1 (ZSON, 2022) to about 52–60% (VLFM 2023/24, then ApexNav and WMNav in 2025). On HM3D v0.2 they reach about 72–81% (WMNav, ApexNav, OpenFrontier, MarvisNav in 2025–26). MP3D is still hard: about 36–50% SR and under 25% SPL. The best results mix a VLM-scored frontier/value map with target-centric detection fusion or verification. Pure LLM "where is it" reasoning (ESC, L3MVN, SG-Nav, UniGoal) gives competitive SR but clearly lower SPL.

### Cited Findings
**Consolidated table (SR / SPL, %).** This is MarvisNav's Table 1. Its values come from the original papers, or from reproductions where the original did not report them. — [MarvisNav, Wang et al., arXiv 2026, Table 1](https://arxiv.org/html/2610.06510)

| Method (venue) | Type | HM3D v0.1 | HM3D v0.2 | MP3D |
|---|---|---|---|---|
| PONI (Ramakrishnan et al., CVPR 2022) | trained | – | – | 31.8 / 12.1 |
| Uni-NaVid (Zhang et al., RSS 2025) | trained VLA | – | 73.7 / 37.1 | – |
| ZSON (Majumdar et al., NeurIPS 2022) | zero-shot, embedding | 25.5 / 12.6 | – | 15.3 / 4.8 |
| CoW (Gadre et al., CVPR 2023) | zero-shot, CLIP | – | – | 7.4 / 3.7 |
| ESC (Zhou et al., ICML 2023) | zero-shot, LLM commonsense | 39.2 / 22.3 | – | 28.7 / 14.2 |
| L3MVN (Yu et al., IROS 2023) | zero-shot, LLM frontier | 50.4 / 23.1 | 36.3 / 15.7 | 34.9 / 14.5 |
| VoroNav (Wu et al., ICML 2024) | zero-shot, LLM + Voronoi | 42.0 / 26.0 | – | – |
| VLFM (Yokoyama et al., ICRA 2024) | zero-shot, BLIP-2 value map | 52.5 / 30.4 | 63.6 / 32.5 | 36.4 / 17.5 |
| OpenFMNav (Kuang et al., NAACL Findings 2024) | zero-shot | 54.9 / 24.4 | – | 37.2 / 15.7 |
| SG-Nav (Yin et al., NeurIPS 2024) | zero-shot, 3D scene graph + LLM | 54.0 / 24.9 | 49.6 / 25.5 | 40.2 / 16.0 |
| InstructNav (Long et al., CoRL 2024) | zero-shot, GPT-4 value maps | – | 58.0 / 20.9 | – |
| TopV-Nav (Zhong et al., arXiv 2024) | MLLM top-view reasoning | 52.0 / 28.6 | – | 35.2 / 16.4 |
| UniGoal (Yin et al., CVPR 2025) | zero-shot, graph matching + LLM | 54.5 / 25.1 | – | 41.0 / 16.4 |
| WMNav (Nie et al., IROS 2025) | VLM world model | 58.1 / 31.2 | 72.2 / 33.3 | 45.4 / 17.2 |
| ApexNav (Zhang et al., RA-L 2025) | adaptive frontier + target fusion | 59.6 / 33.0 | 76.2 / 38.0 | 39.2 / 17.8 |
| DRIVE-Nav (Gao et al., RA-L 2026) | directional VLM reasoning + verification | 55.5 / 35.9 | 72.4 / 41.3 | 41.8 / 22.6 |
| RememNav (Wu et al., arXiv 2026) | memory-augmented | 60.0 / 36.8 | 67.8 / 36.6 | 49.8 / 24.3 |
| OpenFrontier (Padilla et al., RSS 2026) | VL-grounded frontiers | – | 77.3 / 35.6 | 40.7 / 17.8 |
| MarvisNav (Wang et al., arXiv 2026) | topological memory projected into views | 60.5 / 36.2 | 81.2 / 42.5 | 42.1 / 20.4 |

- VLFM's own table, using SPL / SR order: on Gibson VLFM gets 52.2/84.0, against PONI 41.0/73.6 and SemExp 33.9/65.7. On HM3D it gets 30.4/52.5, against supervised PIRLNav 27.1/64.1 and ESC 22.3/39.2. On MP3D it gets 17.5/36.4, against PONI 12.1/31.8 and ESC 14.2/28.7. The authors report SPL gains over prior SOTA of 12% on Gibson, 5% on MP3D and 3% on HM3D. VLFM is the best zero-shot method on all three and beats supervised methods on Gibson and MP3D. — [VLFM, Yokoyama, Ha, Batra, Wang, Bucher, arXiv 2312.03275 (ICRA 2024)](https://arxiv.org/html/2312.03275v1); venue per [MarvisNav refs](https://arxiv.org/html/2610.06510)
- SemExp (Chaplot et al., NeurIPS 2020) is a trained modular semantic-map baseline. It gets 36.0/14.4 SR/SPL on MP3D in ApexNav's table. — [ApexNav](https://arxiv.org/html/2504.14478)
- ApexNav re-ran VLFM under its own settings (VLFM*) and got 50.9/23.6 (HM3D v1), 56.9/27.5 (HM3D v2) and 32.5/15.9 (MP3D). These are clearly below VLFM's reported 52.5/30.4, 63.6/32.5 and 36.4/17.5. TriHelper gets 56.5/25.3 on HM3D v1. ApexNav claims +5.5% SR over TriHelper and +8.6% SPL over VLFM on HM3D v1, and +19.8% SR and +16.9% SPL over VLFM on HM3D v2. — [ApexNav, Zhang, Du, Wu, Zhou, Qi, Ma, Zhou (HKUST-GZ/SUSTech), arXiv 2504.14478](https://arxiv.org/html/2504.14478)
- SG-Nav's own numbers: MP3D 40.2/16.0, HM3D 54.0/24.9, RoboTHOR 47.5/24.0 with GPT-4. LLaMA-7B is only 0.1–0.2 SR lower. The abstract claims ">10% SR" over prior zero-shot SOTA, but Table 1 shows only about 1.5–3.4 SR over OpenFMNav. — [SG-Nav, Yin, Xu, Wu, Zhou, Lu, NeurIPS 2024, arXiv 2410.08189](https://arxiv.org/html/2410.08189v1); [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/098491b37deebbe6c007e69815729e09-Abstract.html)
- VLMnav (end-to-end VLM picks actions from annotated images, arXiv 2411.05755). A secondary summary reports ObjectNav SR 50.7% / SPL 0.21 against PIVOT at 37.0% / 0.12. I could not check this against the paper's table. DyNaVLM's re-run reports VLMnav at 42.8 SR / 0.218 SPL. — [VLMnav arXiv 2411.05755](https://arxiv.org/html/2411.05755v1); [DyNaVLM](https://arxiv.org/html/2506.15096v1)
- A geometry-only frontier scorer, DWFE, reaches 61.1 SR / 36.0 SPL on HM3D v1. That beats InstructNav (58.0/20.9), VLFM (52.5/30.4) and L3MVN (50.4/23.1). The baseline numbers were copied from the InstructNav paper, not re-run. — [Aghaei, Alomrani, Zhang, Biparva (Huawei Noah's Ark), "When Engineering Outruns Intelligence", arXiv 2507.20021, 2025](https://arxiv.org/html/2507.20021v1)
- Newer 2026 claims include AECNav at 84.7 SR / 45.3 SPL on HM3D v2. Its comparison set may differ from the others. — [AECNav, arXiv 2608.10817](https://arxiv.org/pdf/2608.10817) (search-snippet figure; full paper not opened)
- On the open-vocabulary HM3D-OVON benchmark (3,000 val episodes), DRIVE-Nav reports 50.2 SR / 32.6 SPL, against a plain frontier baseline at 42.1 / 22.4. — [DRIVE-Nav, Gao et al., arXiv 2603.28691](https://arxiv.org/html/2603.28691)

### Inferences
- About half the reported improvement since 2023 looks like engineering: waypoint safety, nearest-frontier fallback, re-evaluation settings. VLFM* differs from VLFM by up to 7 SR on the same split, and ApexNav's safe-waypoint ablation is worth +10 SR. Cross-paper differences of under about 5 SR should be treated as noise.
- SPL separates the methods more than SR does. LLM/scene-graph planners (SG-Nav, UniGoal, InstructNav) tie on SR but lose 5–15 SPL points against value-map methods (VLFM, ApexNav, DRIVE-Nav). Dense per-view VLM scoring (what RPT* does) is the most efficient family so far.

### Gaps
- I did not open the original ZSON, ESC, L3MVN, PONI, SemExp or InstructNav papers. Their numbers come from the VLFM, ApexNav and MarvisNav tables.
- I found no Habitat Challenge leaderboard snapshot. The 2023/2024 challenge winners are not covered.
- I did not verify UniGoal's HM3D v0.2 number, or WMNav's numbers in its own paper.

## Q2. How frontier/value scores are computed from VLMs, and what ablations show vs pure frontier exploration

### Takeaway
There are three main ways to score frontiers or directions:
- (a) Embedding similarity: BLIP-2 ITM or CLIP cosine between the current view and a text prompt, projected into a top-down value map with FOV confidence weighting (VLFM, ApexNav, OpenFMNav).
- (b) Prompting a generative VLM to choose or score directions or frontiers (WMNav, DRIVE-Nav, VLMnav, TopV-Nav, OpenFrontier).
- (c) LLM reasoning over a symbolic map or scene graph, turned into frontier scores (L3MVN, ESC, SG-Nav).

Ablations show semantic scores help by only a few SR points over a well-engineered nearest-frontier explorer. About +2–4 SR / +1–5 SPL is typical. They help most when the scores are *peaked*. When scores are flat, the best systems fall back to geometry.

### Cited Findings
- VLFM's value map. BLIP-2 cosine similarity between the RGB frame and the prompt "Seems like there is a <target_object> ahead" is projected into a 2-channel top-down grid (value and confidence). Confidence falls off as cos² from the optical axis to zero at the FOV edges. Occluded cells are masked using depth. Overlapping cells are merged by confidence-weighted averaging. Frontiers are ranked by the value at their location. — [VLFM](https://arxiv.org/html/2312.03275v1)
- VLFM's only ablation is the value-fusion rule (SPL/SR). Replacement gives 26.5/44.5 on HM3D, unweighted average 30.0/51.8, and confidence-weighted average 30.4/52.5. MP3D follows the same pattern (16.6/31.7 → 17.1/35.0 → 17.5/36.4). Simply *overwriting* values costs 8 SR on HM3D. The paper does not ablate a frontier-only (no value map) variant. — [VLFM](https://arxiv.org/html/2312.03275v1)
- VLFM ran on a Boston Dynamics Spot in an office, in real time on a laptop RTX 4090 (16 GB). It used ZoeDepth for target waypoints. Real-world results are qualitative only. — [VLFM](https://arxiv.org/html/2312.03275v1)
- ApexNav's adaptive switching. It computes the max-to-mean ratio r and the standard deviation σ of frontier semantic scores. If r > 1.10 and σ > 0.015 it runs semantic mode, solving a TSP over high-score frontiers. Otherwise it runs geometry mode and goes to the nearest frontier. On HM3D v2, SR/SPL is 76.2/38.0 with switching, 74.4/36.5 with a utility-based blend, and 73.8/36.4 with greedy geometry only. Semantic frontier scoring is therefore worth about +2.4 SR / +1.6 SPL over pure nearest-frontier. — [ApexNav](https://arxiv.org/html/2504.14478)
- DRIVE-Nav groups frontiers into persistent "directions" by clustering bearings (45° span) over weighted-FMM paths. Qwen3-VL picks a direction from representative views. A 240° partial inspection turn replaces full 360° spins. On HM3D-OVON, the frontier baseline gets 42.1/22.4. Directional reasoning raises this to 46.3/27.5 (45.5/26.8 without inspection; 44.5/26.2 without weighted FMM). Adding prompt enrichment and verification gives 50.2/32.6. Latency is about 8 s per direction choice and about 270 ms per SAM3 step. — [DRIVE-Nav](https://arxiv.org/html/2603.28691)
- A geometry-only frontier score (DWFE) beats all the LLM pipelines it compared against on HM3D v1 (61.1/36.0). Adding an LLM vote (SHF) on a 200-episode subset gave only +2.0 SR / +0.9 SPL (57.5→59.5 SR) and about 5 fewer steps. The authors conclude that "frontier geometry, not emergent LLM reasoning" drives most gains. They saw qualitative benefit in kitchens and bathrooms but little in corridors or sparse lofts. Caveat: SHF used ground-truth semantics. — [arXiv 2507.20021](https://arxiv.org/html/2507.20021v1)
- L3MVN uses language to choose the relevant frontier from the semantic map as the long-term goal, in zero-shot and feed-forward variants. Its ablation says the LLM's commonsense makes semantic exploration more efficient. I did not extract exact numbers. — [L3MVN, Yu, Kasaei, Cao, IROS 2023, arXiv 2304.05501](https://arxiv.org/html/2304.05501v2)
- ESC grounds objects and rooms with an open-vocabulary detector. It models LLM commonsense as soft logic predicates (probabilistic soft logic) over frontiers. — [ESC, Zhou et al., ICML 2023, arXiv 2301.13166](https://arxiv.org/html/2301.13166v3)

### Inferences
- RPT*'s per-frontier "probability the target lies that way" from a VLM is closest to WMNav, DRIVE-Nav and VLMnav (generative scoring) rather than VLFM (ITM similarity). The evidence suggests:
  - (i) Fuse scores spatially with FOV-confidence weighting rather than overwriting.
  - (ii) Detect when the score distribution is flat (ApexNav's r/σ test) and fall back to nearest-frontier or coverage.
  - (iii) Expect a semantic gain of only a few SR points on top of a strong explorer, but a larger SPL gain.
- Outdoors from a drone, frontier semantics are often weak: open fields and repetitive terrain give flat scores. An ApexNav-style flat-score detector and a coverage fallback are probably more important there than indoors.

### Gaps
- I found no published "frontier-only vs VLFM" ablation inside the VLFM paper itself. Comparisons are across papers.
- I found no direct head-to-head of ITM-similarity scoring vs prompting a VLM for a probability under identical settings. Multi-view aggregation ablations were also not found.

## Q3. Rooms, regions and scene graphs as search priors: how much do they help?

### Takeaway
Room/region and scene-graph priors give small but consistent gains: about +0.7–2 SR from room nodes, and about +4–14 SR when the whole scene-graph machinery including re-perception is added. Most of the benefit comes from object–object relations and robustness mechanisms, not the room label itself. LLM commonsense on top of good geometry adds about 2 SR.

### Cited Findings
- SG-Nav builds an online hierarchical 3D scene graph of objects, groups and rooms. Rooms are found by prompting the open-vocabulary segmenter with room types. An object links to a room if its mask lies inside the room's mask. The graph is split into subgraphs. An LLM with hierarchical chain-of-thought estimates each subgraph's distance to the goal, and P_sub = 1/distance. Frontier score = Σ_j P_sub_j / D_ij, where D_ij is the distance from the frontier to the subgraph's central object. — [SG-Nav](https://arxiv.org/html/2410.08189v1)
- SG-Nav ablations (SR/SPL):
  - Without scene graph and re-perception: 25.7/12.9 on MP3D, 38.6/18.9 on HM3D.
  - Without re-perception: 36.5/15.0 on MP3D, 49.6/23.6 on HM3D.
  - Full: 40.1/16.0 on MP3D, 53.9/24.8 on HM3D.
  - Room and group nodes (MP3D): neither 38.3, room only 39.0, group only 39.4, both 40.1 SR.
  - Edges: nodes only 38.0, complete graph 40.1.
  - Prompting: plain text 36.5, hierarchical CoT 40.2.

  — [SG-Nav](https://arxiv.org/html/2410.08189v1)
- ApexNav uses an LLM (DeepSeek-V3) per target to generate likely rooms, a list of similar or confusable objects, and an adaptive confidence threshold. — [ApexNav](https://arxiv.org/html/2504.14478)
- ESC uses LLM room–object and object–object commonsense as soft constraints. L3MVN uses LLM frontier selection over the semantic map. Both sit about 10–20 SR below VLFM-class value-map methods on HM3D v1 (39.2 and 50.4 vs 52.5–59.6). — [MarvisNav Table 1](https://arxiv.org/html/2610.06510)
- Semantic priors help most in kitchens and bathrooms and little in corridors or lofts (qualitative). Across the full system, LLM reasoning adds about 2 SR over geometry. — [arXiv 2507.20021](https://arxiv.org/html/2507.20021v1)
- Other floor- and room-aware LLM coarse-to-fine work exists. Example: "Stairway to Success" (arXiv 2505.23019) on multi-floor search. RATE-Nav (arXiv 2506.02354) uses region awareness for termination. — [Stairway](https://arxiv.org/pdf/2505.23019); [RATE-Nav](https://arxiv.org/pdf/2506.02354) (not opened; titles from search)
- Floor changes are a major failure class. VLFM fails all multi-floor episodes, which are 14.6% of HM3D and 9.6% of MP3D. In ApexNav, "different floor" failures are over 13% on HM3D v1 and MP3D. — [VLFM](https://arxiv.org/html/2312.03275v1); [ApexNav](https://arxiv.org/html/2504.14478)

### Inferences
- RPT*'s watershed rooms + LLM labels + oracle region choice matches SG-Nav's room level plus an ESC/L3MVN-style LLM selector. Published evidence says the room label alone is worth about 1 SR. The larger value is in (a) organizing search into a region-level sequence (lower SPL cost) and (b) giving the LLM a compact symbolic map to reason over.
- Outdoors, the analogue of "rooms" is land-use or region segments: road, parking lot, yard, field edge, tree line. These are probably *more* predictive for many outdoor targets (vehicles on roads or lots, people near paths or buildings) than rooms are for household objects. That is an inference; no aerial paper isolating this was found.

### Gaps
- No ablation was found that isolates watershed/Voronoi region segmentation plus LLM region choice against frontier-level choice. VoroNav (ICML 2024, 42.0/26.0 HM3D v1) is the closest, but I did not open it.
- I did not extract ESC's and L3MVN's own room-prior ablation numbers.

## Q4. False positives: how big is the problem and how is it handled?

### Takeaway
False positives are one of the top failure modes. They cause over 11% of failures in ApexNav across all datasets, and they motivate re-perception or verification modules in SG-Nav, ApexNav and DRIVE-Nav. Multi-observation confidence fusion, similar-object lists and VLM confirmation each recover roughly 4–15 SR. Naive single-frame detection with a fixed threshold is very costly: −15 to −21 SR on HM3D in ApexNav's ablation.

### Cited Findings
- ApexNav failure analysis: false positives cause over 11% of failures on every dataset. "Missing target" failures are rare. — [ApexNav](https://arxiv.org/html/2504.14478)
- ApexNav's target-centric semantic fusion:
  - Detections are clustered into object instances, with confidence weighted by detection volume.
  - Confidence is *reduced* when a previously seen object is absent from a new view that should contain it (negative evidence).
  - A target is accepted only above an LLM-set threshold. Lower-confidence candidates are visited only after frontiers run out.

  Ablations, SR/SPL on HM3D v1 / v2 / MP3D:
  - Full: 59.6/33.0, 76.2/38.0, 39.2/17.8.
  - Without fusion: 44.5/25.5, 55.0/29.7, 27.8/14.0.
  - Without fusion but with a high threshold: 55.2/31.2, 68.2/35.0, 37.8/17.2.
  - Max-confidence fusion: 51.4/29.0, 67.9/37.0, 32.1/15.3.
  - Without negative observation: 50.5/29.2, 70.2/37.4, 35.6/16.1.
  - Without similar-object list: 57.0/30.4, 75.0/37.6, 28.7/15.4.

  — [ApexNav](https://arxiv.org/html/2504.14478)
- SG-Nav's re-perception accumulates subgraph probabilities into a credibility score for an observed goal and abandons low-credibility goals. It is worth +4.3 SR on HM3D, +3.6 on MP3D and +5.4 on RoboTHOR. The authors say prior frameworks fail when they detect a false-positive goal. — [SG-Nav](https://arxiv.org/html/2410.08189v1); [project page](https://bagh2178.github.io/SG-Nav)
- DRIVE-Nav's verification. A SAM3 candidate is checked by Qwen3-VL over up to 3 approach frames, with the outputs "completely sure / uncertain / definitely not". "Sure" accepts and "not" rejects at once. "Uncertain" requests another frame, and the candidate is accepted if not rejected within 3 frames. Rejected positions are kept as failed-position memory. Prompt enrichment plus verification lifts HM3D-OVON from 46.3/27.5 to 50.2/32.6. The exact split between the two is ambiguous in the table. Verification takes about 3 s. — [DRIVE-Nav](https://arxiv.org/html/2603.28691)
- Open-vocabulary detectors can give large spurious masks. GLEE labelled most of a frame as "magazine" in InstructNav's pipeline. — [arXiv 2507.20021](https://arxiv.org/html/2507.20021v1)
- Termination and verification-style failures are being studied as their own problem: RATE-Nav, "Region-Aware Termination Enhancement for zero-shot ObjectNav with VLMs". — [RATE-Nav, arXiv 2506.02354](https://arxiv.org/pdf/2506.02354) (not opened)

### Inferences
- RPT*'s detect → mask → depth → close-in → VLM-confirm pipeline is the same design as DRIVE-Nav's approach-frame verification. The ablations suggest three additions:
  - (1) Keep persistent per-instance confidence with *negative* evidence: lower it when the object should be visible but isn't.
  - (2) Get an LLM-generated confusable-object list per target, to put in the VLM confirmation prompt and the detector prompt.
  - (3) Use a failed-position memory so rejected candidates are not revisited.
- On drones, false-positive risk is likely higher. Targets are small in the image and seen at oblique or nadir angles that detectors are rarely trained on. UAV-ON shows success falling sharply for small objects (Q5). Closing in (descending or approaching) before confirming is even more important outdoors.

### Gaps
- No paper gives a dataset-wide false-positive *detection* rate, as opposed to a failure share. The ~11%+ figure is a share of failures, not of detections.
- I did not open the VLFM final version for its failure breakdown. The v1 preprint gives only stair failures.

## Q5. Outdoor and drone applications (aerial ObjectNav, UAV VLN): what changed?

### Takeaway
Aerial object search is much less mature. On UAV-ON (2025, outdoor AirSim/Unreal ObjectNav), the best zero-shot MLLM baseline gets only 7.3% SR, with 26.3% oracle SR. Aerial VLN benchmarks (AerialVLN, CityNav, OpenFly) report roughly 5–23% SR for models against more than 80% for humans. The main new difficulties are termination/stopping, collision, altitude choice, and small targets. Map/landmark grounding helps substantially. A wave of 2026 aerial ObjectNav benchmarks and methods is appearing.

### Cited Findings
- UAV-ON setup (Xiao et al., HIT Shenzhen, arXiv 2508.00288, 2025; ACM MM 2025 per a curated list):
  - Instance-level aerial ObjectNav in 14 outdoor UE/AirSim scenes (village, town, city, park, road, forest, mountain, snow, water) with 1,270 targets.
  - Instructions give name, estimated size and a visual description.
  - Sensors: 4 RGB-D cameras (front, left, right, down). No GPS or map.
  - Actions: continuous parameterized move, ascend/descend, rotate and stop.
  - Success: stop within 20 units. Episodes are limited to 150 steps, and the target starts within 50 units.
  - Data: 10k training and 1k test episodes, including 4 held-out environments.

  — [UAV-ON](https://arxiv.org/html/2508.00288v4); [awesome-uav-vln](https://github.com/earth-insights/awesome-uav-vln)
- UAV-ON results (SR / OSR / SPL):
  - Random: 3.7 / 8.0 / 2.7.
  - CLIP heuristic (CLIP-H): 6.2 / 11.9 / 4.2.
  - Aerial ObjectNav Agent (MLLM), variable-step: 4.2 / 26.3 / 0.9.
  - AOA fixed-step: 7.3 / 17.5 / 4.1.
  - By size for AOA-fixed: small 4.5%, medium 10.5%, large 14.3%.
  - Only 19.9% of AOA-variable episodes end in a Stop. Collisions end 37.9–65.5% of episodes.
  - The authors blame the LLM handling semantics, motion and stopping all at once.

  — [UAV-ON](https://arxiv.org/html/2508.00288v4)
- The OctMem-Agent follow-up ("Memory-Augmented Scene Understanding and Exploration for Open-World Aerial Object-Goal Navigation") evaluates on UAV-ON against OpenFly, AerialVLN, CLIP-H and AOA. It claims the best SR at all object sizes. I did not get the numbers. — [arXiv 2611.38564](https://arxiv.org/pdf/2611.38564)
- Other 2026 aerial object-search works, titles and abstracts from search, not opened:
  - AerialDojo-200K: 205,732 semantic- and image-goal tasks over 42 scenes. It reports that existing MLLMs fall short. — [arXiv 2609.36066](https://arxiv.org/pdf/2609.36066)
  - SearchWorld: world-model "spatial value-grounded imagination" for UAV object search. — [arXiv 2610.09335](https://arxiv.org/pdf/2610.09335)
  - Spatial Belief Fields for language-goal aerial navigation. — [arXiv 2609.05841](https://arxiv.org/pdf/2609.05841)
  - ESARBench for agentic UAV search and rescue. — [arXiv 2605.01371](https://arxiv.org/pdf/2605.01371)
  - AION, aerial *indoor* ObjectNav with dual-policy RL. — [arXiv 2601.15614](https://arxiv.org/pdf/2601.15614)
  - FineCog-Nav, zero-shot UAV navigation. — [arXiv 2604.16298](https://arxiv.org/pdf/2604.16298)
- AerialVLN's best original baseline reached 5.1% SR against 80.8% for human pilots. AerialVLN, CityNav and OpenFly all count success as stopping within 20 m. — [UAV VLN roadmap survey, arXiv 2604.13654](https://arxiv.org/html/2604.13654v1)
- CityNav (real-city aerial VLN built on CityRefer, with a geographic semantic map). Adding the map raised the AerialVLN baseline's unseen-test SR from 1.79% to 6.72%. Humans reach 87.86%. Some trajectories lack landmark annotations. — [CityNav, arXiv 2406.14240](https://www.alphaxiv.org/overview/2406.14240v3); [roadmap survey](https://arxiv.org/html/2604.13654v1)
- OpenFly (multi-engine synthetic platform). OpenFly-Agent (keyframe-aware) beats others by 14.0% and 7.9% SR on seen and unseen scenes. A secondary summary gives best unseen SR as 22.6% against NaVila at 14.7%. — [OpenFly, arXiv 2502.18041](https://arxiv.org/html/2502.18041v7); [summary](https://racine.ai/news/natural-language-drone-control-state-of-the-art)
- A hierarchical onboard aerial VLN framework reports 78.15% / 76.88% SR on AerialVLN / OpenFly. It uses a 5 m threshold and a different setup, so it is not comparable with the 20 m results. — [arXiv 2611.23930](https://arxiv.org/pdf/2611.23930v1); [roadmap survey](https://arxiv.org/html/2604.13654v1)

### Inferences
What changes going outdoors and to drones:
- (1) Stopping and termination become the dominant failure. UAV-ON's OSR is 6× its SR. RPT*'s explicit detect → close-in → confirm stage, separate from the exploration policy, directly addresses the failure that end-to-end MLLM agents show.
- (2) Altitude is a new decision variable. Higher altitude gives more coverage per view but smaller targets and lower detector recall. The success-vs-object-size gradient in UAV-ON is the evidence.
- (3) Frontiers are less natural in open terrain. Value maps over a 2D ground grid, with VLM scores per downward or oblique view sector, transfer more naturally than occupancy frontiers.
- (4) Map and landmark priors (OSM or semantic maps) are a strong substitute for "rooms" (CityNav map ablation +4.9 SR absolute, about 3.75×).
- (5) Collision safety must be handled by a classical layer, not by the VLM.
- RPT*'s modular design (VLM value per view, LLM-labelled regions, detect-then-confirm) is closer to the winning indoor recipe than any baseline reported on UAV-ON. It is a reasonable bet, but there is no published evidence yet on how well it transfers.

### Gaps
- I found no published aerial study that uses VLFM-style value maps or watershed/region LLM selection and reports ablations. The 2026 aerial papers (SearchWorld, Spatial Belief Fields, OctMem) may do so, but I did not open them.
- No real-flight quantitative ObjectNav results were found. VLFM (Spot) and DRIVE-Nav (Unitree G1) real-world tests are qualitative and ground-based.
- UAV-ON's units ("20 units") vs meters are inconsistent across sources.
