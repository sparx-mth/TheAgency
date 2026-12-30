# Multi-Agent / Multi-Robot Semantic Object Search and Object-Goal Navigation (incl. LLM/VLM coordination)

Scope note: Almost all of this work is 2023–2026, indoor (Habitat/HM3D/MP3D, ProcTHOR), and has two to six agents. "Sim" means simulation only. Most of the 2026 entries are arXiv preprints with no venue listed. Several have internal inconsistencies, flagged below.

## Q1. What multi-agent object-goal navigation work exists, and how do results compare with a single agent?

### Takeaway
A small, recent body of work exists. It is mostly zero-shot modular pipelines in which several robots fuse one semantic or occupancy map and a VLM/LLM, or a bidding rule, picks a frontier for each robot. Going from 1 to 2 agents consistently raises success (by +8 to +18 SR points in the cleaner studies). The third agent adds little to SR, though it improves SPL.

### Cited Findings
- **Co-NavGPT**: Bangguo Yu, Qihao Yuan, Kailai Li, Hamidreza Kasaei, Ming Cao (Univ. Groningen). arXiv 2310.07937 (v3 May 2025); the journal version is listed as IEEE RA-L vol. 11 no. 2. The method merges the robots' sub-maps into one global map. GPT-4o then receives a top-view map image with robot positions, one image per candidate frontier, and returns JSON assigning frontiers to robots. Goals are re-planned every 25 steps and a Fast Marching Method (FMM) planner executes them locally — [arXiv v3](https://arxiv.org/html/2310.07937v3); [project page](https://sites.google.com/view/co-navgpt/); [RUG listing](https://research.rug.nl/en/publications/co-navgpt-multirobot-cooperative-visual-semantic-navigation-using/)
  - Sim results on HM3D_v0.2 (1000 val episodes, 6 categories), 2 robots: Co-NavGPT SR 0.666 / SPL 0.368 / DTG 1.684. Baselines: Greedy 0.611/0.328/2.239, Cost-Utility 0.625/0.323/2.030, Random-Sample-on-Map 0.636/0.336/2.048, Multi-SemExp 0.612/0.327/2.234 — [arXiv v3](https://arxiv.org/html/2310.07937v3)
  - Single vs multi: 1 robot with GPT-4o reached SR 0.579 / SPL 0.211, against 0.666 / 0.368 with 2 robots. Swapping in GPT-4o-mini with 2 robots gave 0.641 / 0.307 — [arXiv v3](https://arxiv.org/html/2310.07937v3)
  - Real: two Unitree Go2 quadrupeds with D455 and Livox Mid-360, FAST-LIO2 localization, frames aligned by GICP, compute on an off-board RTX 4090 at about 5 FPS. No quantitative real-world success is reported — [arXiv v3](https://arxiv.org/html/2310.07937v3)
- **MCoCoNav**: Zhixuan Shen, Haonan Luo, Kexun Chen, Fengmao Lv, Tianrui Li (Southwest Jiaotong Univ.). "Enhancing Multi-Robot Semantic Navigation Through Multimodal Chain-of-Thought Score Collaboration", AAAI 2025, arXiv 2412.18292. Code: github FrankZxShen/MCoCoNav. It uses a local INT4 GLM-4V-9B, YOLOv10m and RedNet. Sim only — [arXiv](https://arxiv.org/html/2412.18292v5); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/33607/35762)
  - 2 robots, HM3D: SR 0.716 / SPL 0.387, vs Co-NavGPT (GPT-3.5) 0.661 / 0.331. MP3D: 0.568 / 0.334, vs Random Sampling 0.435 / 0.281. With ground-truth segmentation, HM3D reaches SR 0.872 — [arXiv](https://arxiv.org/html/2412.18292v5)
  - Team-size sweep on HM3D with predicted segmentation:

    | Robots | SR | SPL | Time | Detection traps |
    |---|---|---|---|---|
    | 1 | 0.634 | 0.297 | 744 s | 132 |
    | 2 | 0.716 | 0.387 | 883 s | 156 |
    | 3 | 0.720 | 0.442 | 1110 s | 192 |

    With ground-truth segmentation, SR is 0.736, 0.872 and 0.911 for 1, 2 and 3 robots — [arXiv](https://arxiv.org/html/2412.18292v5)
- **GoalVLM**: MoniJesu James, Amir Atef Habel, Aleksey Fedoseev, Dzmitry Tsetserokou (Skoltech). arXiv 2603.18210, Mar 2026. It is decentralized: BEV semantic maps are fused by max-pooling, agents pick frontiers sequentially and greedily, and a SpaceOM VLM frontier score is blended with a Bayesian UCB value map — [arXiv](https://arxiv.org/html/2603.18210)
  - Sim, GOAT-Bench val_unseen (HM3D), N=2: SR 55.8% / SPL 18.3%. Baselines: Modular GOAT 29.4/17.5, 3D-Mem 28.8/15.8, trained AstraNav-Memory 62.7/56.9 — [arXiv](https://arxiv.org/html/2603.18210)
  - Real: preliminary only. Two quadrotors with RealSense and Vicon tested detection and mapping; closed-loop VLM navigation is future work — [arXiv](https://arxiv.org/html/2603.18210)
- **GoalSwarm** (same Skoltech group): arXiv 2603.12908, Mar 2026. Decentralized multi-UAV zero-shot ObjectNav in Habitat/HM3D with VisFly quadrotor dynamics; sim only. It assumes perfect odometry and comms — [arXiv](https://arxiv.org/html/2603.12908v1)
  - GOAT-Bench object subtasks:

    | Configuration | SR | SPL |
    |---|---|---|
    | Single agent | 10% | 0.078 |
    | Random exploration | 20% | 0.084 |
    | No shared map | 40% | 0.130 |
    | GoalSwarm | 45% | 0.179 |

    These rest on only 10–20 subtasks. A separate 100-episode run gives SR 53.8% / SPL 0.195 — [arXiv](https://arxiv.org/html/2603.12908v1)
- **COMRES-VLM**: Ruiyang Wang, Hao-Lun Hsu, David Hunt, Jiwoo Kim, Shaocheng Luo, Miroslav Pajic (Duke). arXiv 2509.26324 (v3 Mar 2026); the earlier title appears in search as LLM-MCoX. A centralized GPT-4o planner outputs waypoint sequences for all robots in one query, re-planned every 50 steps — [arXiv v3](https://arxiv.org/html/2509.26324v3)
  - Sim with 2, 4 and 6 robots (100 runs per cell). Search with a language prior, 6 robots: 162.24 timesteps, vs 365.94 for AEP+DVC and 370.80 for RACER, a 55.7% reduction. Exploration, 6 robots: 323.02 vs 359.85, a 10.2% reduction — [arXiv v3](https://arxiv.org/html/2509.26324v3)
  - Real: a Unitree Go2 and an X500 quadrotor, with a central PC over Wi-Fi and a 20 s re-plan horizon. Results are qualitative only — [arXiv v3](https://arxiv.org/html/2509.26324v3)
- **SAGR (Semantic Area Graph Reasoning)**: Wang, Hsu, Kim, Pajic. arXiv 2604.16263, Apr 2026. An LLM assigns rooms from a semantic area graph to robots. On HM3D (100 scenarios, sim) it improves semantic search efficiency by up to 18.8% in large environments, with competitive exploration — [arXiv](https://arxiv.org/abs/2604.16263)
- **SayCoNav**: Rajvanshi, Sahu, Shan, Sikka, Chiu (SRI). arXiv 2505.13729, May 2025. Decentralized heterogeneous robots each run an LLM planner at three levels: team strategy, room search/transition, and low level. On MultiON in ProcTHOR (sim) it is up to 44.28% more search-efficient than a multi-robot SayNav extension — [arXiv](https://arxiv.org/html/2505.13729v1)
- **Training-Free Multi-Agent Cooperative Embodied Search from Uncertain Vision-Language Priors**: Fan Pu et al. arXiv 2610.15038, Oct 2026. Sim on 100 Matterport3D cases. It reports better target coverage and efficiency than baselines, but the abstract gives no numbers — [arXiv](https://arxiv.org/abs/2610.15038)
- **HEROIC**: Chauhan, Jain, Zucek, Dang, Conover, Bera. arXiv 2609.19803, Sep 2026. A decentralized air-ground team that communicates in natural language. It reaches the target in 84% of runs across 6 scenes, vs 35–54% for VLM-frontier, frontier, lawnmower and random-walk baselines, and arrives 2–4x sooner. Sim vs real is not stated in the abstract — [arXiv](https://arxiv.org/abs/2609.19803)
- **DM3-Nav**: arXiv 2604.22014. Fully decentralized multi-agent navigation with multimodal goals (category, language, image) over multi-object episodes. It has no central coordinator or shared global state. Details were not verified — [arXiv](https://arxiv.org/pdf/2604.22014.pdf)
- **Aerial-ground hierarchical LLM system**: arXiv 2506.05020. The LLM decomposes tasks and builds a global semantic map, the VLM localizes objects, and the UAV's map guides a ground robot — [arXiv](https://arxiv.org/html/2506.05020v3)
- **Out of scope (named in the brief)**:
  - **MO-DDN** (Wang, Liu et al., NeurIPS 2024) is single-agent multi-object demand-driven navigation, not multi-agent — [NeurIPS](https://papers.nips.cc/paper_files/paper/2024/hash/7565f036ceb20a2c74d341bfaa9fffad-Abstract-Conference.html); [arXiv](https://arxiv.org/html/2410.03488v1)
  - **CoIN / CoIN-Bench** (Taioli et al., ICCV 2025) is human-agent collaborative instance navigation through dialogue, not multi-robot — [ICCV](https://openaccess.thecvf.com/content/ICCV2025/html/Taioli_Collaborative_Instance_Object_Navigation_Leveraging_Uncertainty-Awareness_to_Minimize_Human-Agent_Dialogues_ICCV_2025_paper.html)
- **Single-UAV building blocks**:
  - CityAVOS / PRPSearcher (arXiv 2505.08765): urban UAV object search, 2,420 tasks, object-centric semantic map plus an uncertainty map — [arXiv](https://arxiv.org/html/2505.08765v1)
  - AeroBelief (arXiv 2609.08164): a dual-layer semantic-spatial belief map from VLM observations — [arXiv](https://arxiv.org/pdf/2609.08164)

### Inferences
- In MCoCoNav, the 2→3 robot step adds 0.4 SR points but about 5.5 SPL points, so extra agents mainly shorten paths once success saturates. Time and false-detection traps also grow with team size. For a 3-drone fleet, expect speed gains more than success gains.
- Benchmarks are almost entirely indoor HM3D. Outdoor or aerial multi-agent ObjectNav (Sphera-like) is barely covered: only GoalSwarm (sim UAVs in indoor HM3D) and COMRES-VLM/HEROIC (mixed air-ground).

### Gaps
- No "CoNavBench" was found under that name. No standard multi-agent ObjectNav benchmark exists; each paper builds its own Habitat setup.
- The Co-NavGPT and COMRES-VLM real-world runs have no quantitative results.
- Older learned multi-agent methods (e.g., Multi-SemExp, used only as a baseline here) were not researched in depth.

## Q2. How do they split work?

### Takeaway
Four patterns appear:
1. A shared fused map with a central VLM/LLM assigning frontiers per robot: Co-NavGPT, and COMRES-VLM in one batched query.
2. A shared map as the only communication channel, with each robot choosing its own VLM-scored frontier: MCoCoNav.
3. Decentralized sequential or bidding allocation over a fused value map with a separation penalty: GoalVLM, GoalSwarm.
4. Region- or room-level assignment by an LLM, or by an optimizer over a semantic graph: SAGR, SayCoNav, MILP-based 2610.15038.

### Cited Findings
- **Central VLM frontier assignment**: Co-NavGPT gives GPT-4o per-frontier map images with robot positions. The VLM returns a frontier→robot JSON mapping, falling back to random explored points if no frontier is viable — [Co-NavGPT](https://arxiv.org/html/2310.07937v3)
- **Batched central planning**: COMRES-VLM criticizes CoNavGPT and MCoCoNav for needing sequential per-robot queries. It instead outputs all robots' waypoint sequences in one query over a fused occupancy map with a skeleton, frontiers and robot overlays. It costs 6.74 s per re-plan cycle (RACER 3.16 s, AEP+DVC 0.23 s), and the greedy nearest-frontier fallback fires in under 1% of runs — [COMRES-VLM](https://arxiv.org/html/2509.26324v3)
- **Map-as-bridge, decentralized**: In MCoCoNav, the global semantic map is the "direct communication bridge." Each robot computes two scores:
  - an exploration score, from the VLM's P("Yes") on its own view;
  - a judgment score, from the VLM's view of the global map annotated with frontier and history-node letters.

  These combine into a field-of-view score. If it falls below 0.5, the robot backtracks to the best history node; a final VLM multiple-choice step picks among up to 4 frontiers — [MCoCoNav](https://arxiv.org/html/2412.18292v5)
- **Bidding with semantic utility**: In GoalSwarm, UAVs bid on frontiers with UCB value-map utility (β=1.7), FMM geodesic cost, frontier size and an inter-UAV separation penalty; the highest bidder wins conflicts. Maps sync every 25 steps at about 6.6 MB uncompressed — [GoalSwarm](https://arxiv.org/html/2603.12908v1)
- **Sequential greedy**: In GoalVLM, agent a0 picks a frontier first and a1 picks from the rest. VLM frontier scores are blended with the Bayesian UCB value map (w=0.35) — [GoalVLM](https://arxiv.org/html/2603.18210)
- **Room/region assignment**: SAGR's LLM assigns semantic rooms to robots, and deterministic frontier planning then runs inside each room — [SAGR](https://arxiv.org/abs/2604.16263). SayCoNav's LLM writes a team strategy, then per-robot room search and transition plans that update as robots share information — [SayCoNav](https://arxiv.org/html/2505.13729v1)
- **Optimization with LLM priors**: 2610.15038 has the MLLM propose semantic zones, target-location scores and uncertain connections only as hypotheses. A rolling-horizon multi-agent MILP allocates work with a lexicographic objective: first target reward, then distance, uncertain-edge use and revisits — [arXiv 2610.15038](https://arxiv.org/abs/2610.15038)
- **Role-based**: HEROIC sets roles from sensor properties and a scale law, which fixes altitude and sweep spacing. Aerial agents switch to triage, escort or route-guide roles when the required altitude falls below the safe minimum — [HEROIC](https://arxiv.org/abs/2609.19803)

### Inferences
- For a fleet that already shares maps, poses and target claims, GoalSwarm's bidding (VLM/value-map utility minus path cost minus a separation penalty, conflicts to the highest bidder) maps most directly onto existing claim machinery, and needs no per-cycle central VLM call.
- The more recent work (SAGR, 2610.15038) uses the LLM to propose regions or priors, while a deterministic allocator or optimizer does the actual split. This avoids per-robot LLM latency and hallucinated assignments.

### Gaps
- No paper compares central-VLM, bidding and region-assignment allocation head to head on one benchmark.
- How allocation degrades under communication loss is largely unstudied: GoalSwarm assumes perfect comms, and COMRES-VLM uses central Wi-Fi.

## Q3. How do they share detections and confirm them across agents?

### Takeaway
Confirmation is almost always per agent, from multiple frames by the same robot (≥2 consecutive detections above a confidence gate), sometimes followed by a close-range approach. Explicit "A detects, B verifies" protocols are rare. Detections are shared implicitly, by writing into the fused semantic map or value map.

### Cited Findings
- Co-NavGPT has no explicit confirmation step; it only cleans the fused point cloud with DBSCAN. About 20% of failures come from detection errors, including stopping early at false detections — [Co-NavGPT](https://arxiv.org/html/2310.07937v3)
- MCoCoNav's detection traps rise with team size (132 → 156 → 192 for 1 → 3 robots): sharing a map spreads each robot's false positives to the whole team. Ground-truth segmentation lifts 3-robot SR from 0.720 to 0.911, so perception, not coordination, is the main bottleneck — [MCoCoNav](https://arxiv.org/html/2412.18292v5)
- GoalVLM's Goal Projector back-projects SAM3 detections through depth into the shared BEV map. It requires multi-view confirmation (≥2 detections above 0.30 confidence) before approaching — [GoalVLM](https://arxiv.org/html/2603.18210)
- GoalSwarm gates on confidence 0.3 and 2 consecutive frames within a sliding window. Detections update a per-cell Bayesian mean and variance in the value map, so other UAVs see the raised belief through the fused map — [GoalSwarm](https://arxiv.org/html/2603.12908v1)
- HEROIC keeps evidential beliefs per robot: bearing rays for positive evidence and a log-odds posterior for negative evidence. These are exchanged as natural-language messages rather than dense maps, and arrival requires close-range verification — [HEROIC](https://arxiv.org/abs/2609.19803)
- In multi-robot mission planning in dynamic semantic environments (arXiv 2209.06323), priors over target labels are updated as a drone gets closer. It may discover the target is a different class, which re-plans the mission — [arXiv 2209.06323](https://arxiv.org/pdf/2209.06323)

### Inferences
- A cross-agent "claim, then verify by a second drone from a different viewpoint" step is an open opportunity. The evidence says detection errors grow with team size and dominate failures, so a second-view verification by another agent should pay off more than it would for a single agent.
- Sharing detections as belief-map evidence, positive and negative, rather than as hard goals limits false-positive spread. GoalSwarm's Bayesian map and HEROIC's log-odds negative evidence are the templates.

### Gaps
- I found no paper that quantifies a dedicated inter-agent verification protocol (one agent detects, a different agent re-observes) against single-agent multi-frame confirmation.

## Q4. Value of semantic priors in the multi-agent setting vs simply more agents

### Takeaway
The evidence is mixed and depends on the benchmark. In GoalVLM, adding a second agent mattered far more than VLM frontier reasoning: +17.6 SR points for the agent, vs +2.2 for VLM reasoning. In COMRES-VLM, a language prior about the target location more than doubled search speed, while VLM coordination alone gave about 10–15%. Priors pay when they carry real information about where the target is; generic VLM frontier scoring adds little on top of good multi-agent coverage.

### Cited Findings
- GoalVLM ablation (val_seen, 137 subtasks):
  - Removing VLM frontier reasoning: SR 56.2% → 54.0%, SPL 16.3 → 15.0.
  - Going from N=2 to N=1: SR 56.2% → 38.6%, DTG 1.37 → 2.00 m.

  The paper's text and table disagree on the N=1 figure (32.0% vs 38.6%) — [GoalVLM](https://arxiv.org/html/2603.18210)
- COMRES-VLM, medium maps (4 robots), ablation of what the VLM sees (completion timesteps, explore / search):

  | Variant | Explore | Search |
  |---|---|---|
  | Vision only | 253.64 | 240.87 |
  | + skeleton | 244.84 | 225.73 |
  | + skeleton + prior | 243.05 | 105.72 |
  | Full (+ frontiers) | 214.25 | 185.68 |

  The prior halves search time. Adding frontier annotations hurt search when a prior was present — [COMRES-VLM](https://arxiv.org/html/2509.26324v3)
- Co-NavGPT: the 1→2 robot step (SR 0.579→0.666) was a larger gain than swapping GPT-4o-mini for GPT-4o with 2 robots (0.641→0.666), or a richer visual prompt (0.645→0.666) — [Co-NavGPT](https://arxiv.org/html/2310.07937v3)
- MCoCoNav: the 1→2 robot gain (+8.2 SR) is comparable to its gain over the weakest ablation (0.648 → 0.716 SR). Its VLM choice also matters: Co-NavGPT with GLM-4V scored SR 0.598, vs 0.661 with GPT-3.5 — [MCoCoNav](https://arxiv.org/html/2412.18292v5)
- SAGR reports semantic room reasoning improving search efficiency by up to 18.8% in large environments, with only competitive exploration. Semantic structure helps search specifically, and more in larger spaces — [SAGR](https://arxiv.org/abs/2604.16263)
- GoalSwarm: a shared map raised SR from 40% (no shared map) to 45%. Both are well above single-agent (10%) and random exploration (20%), but the samples are tiny — [GoalSwarm](https://arxiv.org/html/2603.12908v1)

### Inferences
- For a 3-drone fleet that already shares maps and claims, the marginal value of VLM frontier scoring may be small unless it injects target-specific priors, such as LLM-labelled regions likely to contain the target. Prioritize: (1) region priors that change where drones go, (2) allocation that avoids overlap, and (3) false-positive control. Generic per-frontier VLM scores come after these.
- Larger and outdoor areas (SAGR's "large environments") are where semantic region priors matter most, which favours the user's streets scenario.

### Gaps
- No study crosses team size (1/2/3) with prior on/off in a factorial design. GoalVLM's ablation is the closest, but it is small and internally inconsistent.

## Q5. Probabilistic multi-robot target search combining belief maps with semantic cues

### Takeaway
A few 2025–2026 works merge Bayesian or evidential belief maps with VLM/LLM semantic cues for multi-robot search: GoalSwarm, GoalVLM, HEROIC and 2610.15038. Single-UAV belief-map methods (AeroBelief, GET, CityAVOS) offer reusable components. No paper uses an LLM to seed a shared prior probability map that several drones then jointly update and allocate over.

### Cited Findings
- GoalSwarm / GoalVLM use a Bayesian Value Map: per-cell goal-relevance mean and variance, updated from multi-view detections, with UCB frontier scoring. In GoalVLM this is blended with VLM frontier scores (w=0.35); in GoalSwarm it feeds frontier bids — [GoalSwarm](https://arxiv.org/html/2603.12908v1); [GoalVLM](https://arxiv.org/html/2603.18210)
- HEROIC keeps a per-robot evidential belief: positive evidence as bearing rays, negative evidence as a log-odds posterior, exchanged in natural language. It reaches the target in 84% of runs vs 35–54% for baselines — [HEROIC](https://arxiv.org/abs/2609.19803)
- 2610.15038 treats MLLM outputs (zones, target-location scores, connections) as uncertain priors, refined online by observation and graph context, and feeds them to a MILP planner — [arXiv 2610.15038](https://arxiv.org/abs/2610.15038)
- GET (arXiv 2505.20828), single robot: an LLM framework with a real-time semantic octomap and a multi-layer task probability map that records the environment and past experience — [arXiv](https://arxiv.org/html/2505.20828v2)
- AeroBelief (arXiv 2609.08164), single UAV: turns transient VLM observations into a persistent dual-layer semantic-spatial belief map. Code: github.com/Shawnjx/AeroBelief — [arXiv](https://arxiv.org/pdf/2609.08164)
- CityAVOS / PRPSearcher (arXiv 2505.08765), single UAV, urban: an object-centric semantic map plus an uncertainty map, benchmarked on 2,420 tasks in 6 categories — [arXiv](https://arxiv.org/html/2505.08765v1)

### Inferences
- A natural design for the fleet:
  - an LLM/VLM-seeded prior over regions (from the existing LLM-labelled regions);
  - a shared Bayesian/log-odds belief map with negative evidence from each drone's footprint;
  - bids on expected information or detection gain, minus path cost, minus a separation penalty.

  This combines the GoalSwarm, HEROIC and 2610.15038 ideas.

### Gaps
- Classical (non-LLM) multi-robot probabilistic search literature was not covered here; other researchers may cover it.
- Many of the 2026 preprints have no full-text quantitative tables checked beyond their abstracts: SAGR, 2610.15038, HEROIC and DM3-Nav.
