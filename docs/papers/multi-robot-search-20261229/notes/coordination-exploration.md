# Coordination Methods for Multi-Robot (Multi-UAV) Exploration of Unknown Environments

Context: the user's system is 3 drones, each running a FALCON-style hierarchical frontier explorer (local viewpoint coverage plus global frontier selection with A*), sharing map patches, poses and target claims. A claim-based scheme is closest to Burgard et al.'s utility-discount coordination and to the auction family. The strongest recent aerial results (RACER, the MR-DTG Voronoi work, C2-Explorer) instead partition the *unknown space* (or a graph of it) and assign regions, not individual frontiers.

## Q1. Canonical methods and their measured gains over uncoordinated exploration

### Takeaway
The classic progression runs: nearest-frontier per robot (Yamauchi), then utility discounting of claimed targets (Burgard), then auctions/markets (Simmons, Zlot), then balanced spatial or assignment methods (MinPos, Hungarian, Voronoi segmentation of Wurm). All report significant gains over uncoordinated robots, which can duplicate each other's paths. Most of the evidence is 2D ground-robot simulation, and the gains are mostly shown as plots rather than headline percentages. Among these methods, the gap between a sensible greedy coordination and "optimal" joint assignment is small.

### Cited Findings
- **Yamauchi frontier exploration (single robot, then multi-robot):** frontier-based exploration, plus a multi-robot extension in which each robot goes to its nearest frontier while sharing a map. The survey notes that this nearest-frontier rule causes repeated coverage and lets one robot block another's exploration. — [Wang et al., "Multi-Robot System for Cooperative Exploration in Unknown Environments: A Survey," arXiv:2503.07278, 2025](https://arxiv.org/html/2503.07278v2)
- RACER's related-work section describes the first decentralized multi-robot exploration as one where all robots share map information and move to their closest frontiers: "the coordination is not effective enough since more than one robot may move to the same place." — [Zhou, Xu, Shen, RACER, IEEE T-RO 2023, arXiv:2209.08533](https://arxiv.org/pdf/2209.08533)
- **Burgard, Moors, Stachniss, Schneider, "Coordinated multi-robot exploration," IEEE T-RO 21(3):376-386, 2005.**
  - Method: each target's utility is the unexplored area visible from it. Assignment is iterative and greedy: the best robot-target pair is chosen, then the utility of targets whose visible area overlaps the assigned one is discounted for the other robots. This is the canonical "claim" mechanism. — [dblp](https://dblp.uni-trier.de/rec/journals/trob/BurgardMSS05.html); [paper PDF](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/burgard05tro.pdf)
  - Results: 45 simulation runs per environment (unstructured, office, corridor) and team size, with teams of up to about 20 robots. "the team using our algorithm significantly outperforms the uncoordinated system with respect to the exploration time," mainly because robots spread out better. Joint assignment by randomized search with hill-climbing over all permutations was "usually ... slightly better ... although the improvement is not significant," at much higher compute cost. — [Burgard et al. 2005 PDF](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/burgard05tro.pdf)
  - Documented failure of greedy sequential assignment: with two rooms off a corridor, greedy sends robot 2 to the nearer room and robot 1 to the far one, so makespan is suboptimal. The fix is to penalize *squared* travel cost so that trajectories are balanced, since completion time depends on the longest trajectory. — [Burgard et al. 2005 PDF](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/burgard05tro.pdf)
  - Limited communication (simulation, 1-5 robots, 7 communication ranges, 45 runs each): near-zero range makes coordinated and uncoordinated behave similarly. "a communication range of 30% of the diameter of the environment appears to be sufficient to yield the same performance as with unlimited communication." — [Burgard et al. 2005 PDF](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/burgard05tro.pdf)
  - Real robots were also used (a coordinated vs uncoordinated two-robot illustration). The quantitative curves are simulation. — same source
- **Market/auction methods:** Zlot, Stentz, Dias, Thayer, "Multi-Robot Exploration Controlled by a Market Economy," ICRA 2002, pp. 3016-3023. The approach maximizes information gain minus cost through a market. It tolerates robots joining or leaving and communication failures, and was demonstrated on a real robot team. — [CMU RI page](https://ri.cmu.edu/publications/multi-robot-exploration-controlled-by-a-market-economy); [PDF](https://cs.uwaterloo.ca/~klarson/teaching/W06-886/papers/Zlot02.pdf). Berhault et al. extended this to combinatorial auctions, which reduce travel distance relative to single-item auctions. — [Wang et al. survey 2025](https://arxiv.org/html/2503.07278v2)
- **MinPos** (Bautin, Simonin, Charpillet, 2012): each robot is assigned the frontier for which the fewest robots are closer by path distance (wavefront). "Experimental results in simulation show that this algorithm gives better results than a greedy allocation while having a lower computation." — [HAL hal-00757960](https://hal.archives-ouvertes.fr/hal-00757960)
- **coExplore (2023)** extends MinPos with Hungarian assignment plus information gain. It reports about 5% improvement over earlier methods across scenarios (about 6% in structured environments), in simulation. It also notes that iterative greedy assignment can be globally suboptimal and that Hungarian is competitive. — [arXiv:2303.17459](https://arxiv.org/pdf/2303.17459)
- **Voronoi segmentation (Wurm, Stachniss, Burgard, IROS 2008):** the map is segmented using a Voronoi graph and robots are assigned to segments with the Hungarian method, so that each robot works a separate local region. — [Wang et al. survey](https://arxiv.org/html/2503.07278v2); [Wurm et al. 2008 PDF](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/wurm08iros.pdf). The survey's caveat is that segmentation methods can leave some robots idle while others take complex regions (workload imbalance).
- **Benchmarking of allocation strategies:** Faigl and Kulich (ECMR 2015) propose a reproducible methodology and compare five frontier-allocation strategies — [PDF](https://imr.ciirc.cvut.cz/uploads/Papers-pdfs/Faigl15ecmr.pdf). Faigl, Simonin, Charpillet (EUMAS 2014) compare five task-allocation algorithms, including greedy and MinPos-style methods, under execution constraints — [PDF](https://comrob.fel.cvut.cz/papers/eumas14mre.pdf).
- **Taxonomy (2025 survey):** task allocation is classified as iterative/utility (Burgard), metaheuristic, market/auction, TSP/VRP-based (Faigl's mTSP clustering, RACER's CVRP), and RL-based. Gerkey's classification puts exploration allocation in ST-MR-TA. — [Wang et al. 2025](https://arxiv.org/html/2503.07278v2)

### Inferences
- The user's "share target claims" design is essentially Burgard 2005 (claim, then discount) made decentralized. The literature says this captures most of the gain over uncoordinated exploration, and fancier joint assignment adds only a few percent (Burgard: not significant; coExplore: about 5%). The larger remaining gains in recent aerial work come from changing the *task unit* (regions instead of frontiers) and from balancing makespan.
- Burgard's squared-distance trick is a cheap makespan fix applicable to a claim-based scheme.

### Gaps
- I could not extract exact numeric speedups (for example, "X% less time than uncoordinated") from Burgard 2005. They appear only as plots. Zlot 2002 and MinPos 2012 numbers were not retrieved, only the abstracts' qualitative claims. Simmons et al. 2000 ("Coordination for multi-robot exploration and mapping," AAAI) was not fetched.

## Q2. Recent (2019-2026) multi-UAV exploration planners and reported results

### Takeaway
The HKUST/ZJU lineage moved from FUEL (single UAV, hierarchical, 3-8x faster than prior planners) to RACER (decentralized multi-UAV, region partition with pairwise CVRP), then to FALCON (single UAV, coverage-path guidance, 13.8-29.7% faster than state of the art). RACER is the de facto multi-UAV baseline. Later work beats it by 18-43% using graph/topological task units (MR-DTG Voronoi, C2-Explorer) and drastically lower communication. Almost all quantitative comparisons are in simulation, and real flights are demonstrations without baselines.

### Cited Findings
- **FUEL** (Zhou, Zhang, Chen, Shen, RA-L 2021): incremental frontier information structure plus hierarchical planning. Reports 3-8x faster exploration than state-of-the-art approaches. — [arXiv:2010.11561](https://arxiv.org/pdf/2010.11561)
- **FALCON** (Zhang, Chen, Feng, Zhou, Shen, arXiv:2407.00577, 2024, revised 2025): a connectivity-aware space decomposition gives a global coverage path over zones, which guides a local planner that orders frontier viewpoints, followed by minimum-time trajectories. It is 13.81%-29.67% faster than state-of-the-art planners in benchmarks (simulation), with real-world fully onboard flights. It also introduces an evaluation environment and the "VECO" criteria. FALCON itself is a *single-UAV* planner. — [arXiv:2407.00577](https://arxiv.org/abs/2407.00577v2)
- **RACER** (Zhou, Xu, Shen, IEEE T-RO 2023, arXiv:2209.08533): fully decentralized. Unknown space is decomposed into an online "hgrid". Pairs of nearby drones repartition cells by solving a CVRP (coverage path length plus capacity based on unknown volume), using only asynchronous pairwise communication. Each drone then runs FUEL-style planning guided by its coverage path. Map chunks are broadcast over UDP with bookkeeping and relay, and trajectories are shared for collision avoidance. — [arXiv PDF](https://arxiv.org/pdf/2209.08533); [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/10038280)
  - Simulation, 4 drones, Pillar and Office scenes, vmax 1.5 m/s, 5 runs each, ideal communication. Exploration time in seconds:
    - Pillar: RACER 38.5, Iter (Burgard-style central greedy) 51.6, mTSP (central) 45.9, Pair (Klodt pairwise frontier) 48.2, Auc (Smith auction) 51.6.
    - Office: RACER 35.8, Iter 49.4, mTSP 45.0, Pair 47.7, Auc 50.6.
    - That is about 25-28% faster than greedy/auction frontier allocation and about 16-20% faster than centralized mTSP. Total path length: 171 m vs 187-213 m (Pillar). — [RACER Table III](https://arxiv.org/pdf/2209.08533)
  - Ablation: using frontier clusters as task units (NoHgrid) gave 48.6 s vs 38.9 s for the full method (Pillar). Region cells with mTSP gave 44.0 s, and CVRP balancing brought it to 38.9 s. The authors argue that "a large unexplored area may lie behind a small frontier cluster, and vice versa," so frontier allocation unbalances workloads, while disjoint cells prevent drones visiting the same places. — [RACER Table I](https://arxiv.org/pdf/2209.08533)
  - Coverage-path guidance vs pure FUEL-style frontier tour (single drone): 86.7 s vs 103.7 s (Pillar) and 96.9 s vs 120.7 s (Office). Without a global coverage path "the quadrotor frequently moves to another region before thoroughly exploring one" and must revisit. — [RACER Table II](https://arxiv.org/pdf/2209.08533)
  - Pairwise decentralized vs centralized VRP: path-length ratio 1.009-1.031, so suboptimality is marginal. — [RACER Table IV](https://arxiv.org/pdf/2209.08533)
  - Bandwidth: partition plus trajectory messages under 50 kB/s; map data dominates. — same
  - Real flights (onboard only, no central server): 2 drones in a 10x6x2 m cluttered indoor space explored in 23 s, plus 3-drone indoor and 3-drone forest runs. These are demonstrations with no baseline comparison. — same
- **MR-DTG graph Voronoi partition** (Dong, Xi, Zhang et al., arXiv:2408.05808, IROS 2024): drones share a sparse multi-robot dynamic topological graph instead of occupancy submaps, and graph-Voronoi partition assigns graph nodes to the closest drone by actual motion cost. Gazebo/RotorS simulation, 10 runs each, compared only to RACER. — [arXiv:2408.05808](https://arxiv.org/pdf/2408.05808)
  - Small Maze (40x20x3 m), exploration time to 95% coverage: RACER 115.6 / 100.8 / 82.1 s and proposed 94.5 / 69.8 / 57.4 s for 3 / 5 / 10 UAVs.
  - Large Maze (40x40x3 m): RACER 259.9 / 204.2 / 191.8 s and proposed 202.6 / 148.2 / 118.4 s.
  - Overall 18.3-38.3% faster than RACER, 93.5-95.6% less communication volume, and at least 10x lower compute. Real-world: 6 UAVs with Livox MID360 outdoors (40x24x3 m) explored most of the space in 67.2 s using 14.47 MB total communication. — same
- **C2-Explorer** (Yan, Zhang, ..., Boyu Zhou, Jie Mei, arXiv:2603.07699, March 2026): a connectivity graph splits disconnected unknown regions into task units, and a neighborhood penalty keeps each drone's task sequence contiguous. It reports 43.1% lower average exploration time and 33.3% shorter paths than unnamed SOTA baselines, in simulation plus real flights. Code is announced at github.com/Robotics-STAR-Lab/C2-Explorer. — [arXiv:2603.07699](https://arxiv.org/abs/2603.07699)
- **MUI-TARE** (Yan et al., IEEE RA-L 2023, CMU): multi-agent TARE with unknown initial relative poses, using sub-map merging (AutoMerge) and joint global planning after merging. Exploration time (simulation):
  - Campus: mTARE (independent TARE per agent) 1450 / 1234 s vs MUI-TARE 951 / 818 s for 2 / 3 agents.
  - Garage: mTARE 2502 / 1989 s vs MUI-TARE 1665 / 1023 s.
  - The paper says this is "52%/51% faster." Note the convention: that figure is mTARE time / MUI-TARE time minus 1. As a reduction of mTARE's time it is about 34-49%. — [arXiv:2209.10775](https://arxiv.org/pdf/2209.10775); [RA-L PDF](https://wonderren.github.io/files/yan23_MUITARE_RAL.pdf)
- **Agent-server architecture** (Bartolomei, Karrer, Chli, IROS 2020): centralized server does dense mapping and global planning, with agents doing local estimation. Photorealistic simulation with up to 4 UAVs. — [ETH research collection](https://research-collection.ethz.ch/handle/20.500.11850/441280)
- **Other 2024-2026 decentralized multi-UAV planners** (not deeply read): DEBS (bio-inspired self-aggregation, pairwise interaction under communication limits, 2025) — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1874490725003015); 3D multi-robot exploration with two-level coordination and prioritization — [arXiv:2307.02417](https://arxiv.org/pdf/2307.02417).
- **Learning-based multi-agent exploration:**
  - MARVEL (Chiun, Zhang, Wang, Cao, Sartoretti, arXiv:2502.20217, 2025): decentralized MARL with graph attention for constrained-FoV robots, tested in environments up to 90x90 m. It claims to outperform SOTA planners on multiple metrics and generalizes across team sizes, with a deployment on real drones. The abstract gives no numbers. — [arXiv:2502.20217](https://arxiv.org/abs/2502.20217)
  - IR2 (Tan, Ma, Sartoretti, 2024): RL for implicit rendezvous under sparse connectivity — [arXiv:2409.04730](https://arxiv.org/abs/2409.04730v1).
  - Privileged RL plus communication learning for bandwidth-limited exploration (Ma, Liang, Sartoretti, 2024) — [arXiv:2407.20203](https://arxiv.org/html/2407.20203v1).
  - The 2025 survey lists RL limitations as poor generalization to unseen scenes and difficulty with large solution spaces. — [Wang et al. 2025](https://arxiv.org/html/2503.07278v2)

### Inferences
- The user runs FALCON per drone (coverage-path guided) but coordinates at the *frontier/target claim* level. RACER's ablation is the most directly relevant evidence: switching from frontier-cluster allocation to disjoint region allocation with balanced coverage paths cut exploration time by about 20% (48.6 s to 38.9 s) with 4 drones. FALCON's zone decomposition already provides natural region units, so assigning FALCON zones (not frontiers) to drones, with capacity based on unknown volume, is the literature-backed upgrade.
- MR-DTG suggests the map-patch sharing could be replaced or augmented by sharing a sparse topological graph if bandwidth becomes an issue.

### Gaps
- No paper found compares a multi-UAV FALCON variant directly. C2-Explorer's baselines and team sizes were not visible in the abstract. MARVEL and learning-based results were not quantified here. FALCON's exact per-scene numbers were not extracted.

## Q3. Redundancy/overlap metrics and coordination failure modes

### Takeaway
Overlap is mostly measured indirectly, through total path length, path intersections, and time to a coverage threshold such as 95%, rather than by an explicit "redundant volume" metric. The documented failure modes are:
- several robots heading to the same frontier
- robots blocking each other
- unbalanced workloads (a small frontier hiding a large region)
- greedy assignments that are suboptimal for makespan
- revisits caused by jumping between regions
- redundant re-exploration when communication drops

Mitigations in the literature are disjoint region partitions, joint or balanced assignment, trajectory sharing with replanning, and map relay.

### Cited Findings
- **Same-target conflicts and mutual blocking** under nearest-frontier coordination: [Wang et al. survey 2025](https://arxiv.org/html/2503.07278v2); [RACER](https://arxiv.org/pdf/2209.08533). Burgard notes that uncoordinated robots "would choose the same target" and could follow the same path, so a team would take as long as a single robot. — [Burgard 2005](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/burgard05tro.pdf)
- **Frontier-based allocation ignores actual regions explored,** causing "interference among robots and inequitable workload allocation." Without global coverage routes, "UAVs may redundantly revisit the same regions." — [RACER](https://arxiv.org/pdf/2209.08533)
- **Overlap evidence through path metrics:** in RACER's comparison, baselines' paths "are longer and have more intersections," whereas region partition gives "minor interference." Total path lengths are reported alongside time. — [RACER](https://arxiv.org/pdf/2209.08533)
- **Communication loss causes redundant re-exploration.** In RACER's simulations at 10 m and 5 m communication range, the frontier-based Pair and Auc methods degraded to 60.2 s and 62.3 s (Pillar, 5 m), with paths of 271-279 m, because drones "are less aware of which areas have already been explored by others ... may explore the same regions redundantly." RACER degraded to only 46.4 s because disjoint cells mean a drone "does not visit regions assigned to others, even if communication is lost." — [RACER Table III](https://arxiv.org/pdf/2209.08533)
- **Greedy assignment is suboptimal for makespan** (corridor/two-room example). Fix: squared-cost penalty, or a joint assignment such as Hungarian. — [Burgard 2005](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/burgard05tro.pdf); [coExplore](https://arxiv.org/pdf/2303.17459)
- **Inter-drone collision avoidance:** in RACER each drone periodically broadcasts its B-spline trajectory. A penalty term enforces minimum distance to neighbours' trajectories, using an ellipsoidal metric that accounts for downwash. On a detected conflict the drone immediately replans to the *same* viewpoint, which avoids treating teammates as static obstacles that invalidate goals. — [RACER Sec. VI-B3](https://arxiv.org/pdf/2209.08533)
- **Map-sharing robustness:** RACER broadcasts voxel chunks over UDP and periodically broadcasts a bookkeeping list so that peers can request missing chunks and relay them, which tolerates packet loss and range limits. — [RACER Sec. VII-A](https://arxiv.org/pdf/2209.08533)
- **Auction pathologies:** auctions can produce unfair or inefficient allocation (strategic bidding) and require multiple robots to be stably connected at once. — [Wang et al. survey](https://arxiv.org/html/2503.07278v2); [RACER related work](https://arxiv.org/pdf/2209.08533)
- **Voronoi/segmentation pathology:** idle robots and imbalanced regions. — [Wang et al. survey](https://arxiv.org/html/2503.07278v2)
- **Pairwise negotiation issues** ("inequitable interaction chance and conflicting interactions") are handled in RACER with a request-response scheme. — [RACER](https://arxiv.org/pdf/2209.08533)

### Inferences
- For a claims-based fleet, the likely failure modes are:
  - claim churn and oscillation when utilities change
  - stale claims after packet loss, which can lead to duplicated targets or orphaned frontiers
  - goal invalidation when a teammate's body is fused into the map as an obstacle
  - imbalance when a "small" claimed frontier leads into a large region
- Mitigations in the literature: claim regions rather than points; keep claim timestamps and expiry, as RACER's pairwise timestamps do; filter teammates out of the occupancy map and handle them through trajectory-level avoidance; use squared or makespan-aware costs.
- A useful explicit overlap metric (not standardized in these papers) is the fraction of each drone's newly-observed voxels that were already known to the team, together with total path length and time-to-95%.

### Gaps
- I found no paper that explicitly quantifies deadlocks or oscillation rates in multi-UAV exploration. These are discussed qualitatively at most. No standard "redundancy ratio" metric was found in the sources read.

## Q4. Speedup from adding robots: diminishing returns

### Takeaway
Adding robots consistently helps, but sublinearly. In RACER's numbers, going from 3 to 10 UAVs (3.3x the robots) gives only about 1.4x faster exploration. MUI-TARE's gain from 2 to 3 agents is about 16-39% depending on scene. Burgard found that coordination benefit vanishes when communication range is near zero. Better task units (graph partitions) scale better than pairwise frontier/cell schemes.

### Cited Findings
- RACER, as a baseline in MR-DTG's simulations, exploration time for 3 / 5 / 10 UAVs:
  - Small Maze: 115.6 / 100.8 / 82.1 s, so 10 UAVs give a 1.41x speedup over 3.
  - Large Maze: 259.9 / 204.2 / 191.8 s, so 5 to 10 UAVs gives only about 6%.
  - MR-DTG scales better: Small 94.5 / 69.8 / 57.4 s (1.65x) and Large 202.6 / 148.2 / 118.4 s (1.71x). The authors attribute RACER's weaker scaling to pairwise cooperation not considering the rest of the swarm. — [arXiv:2408.05808 Table I](https://arxiv.org/pdf/2408.05808)
- RACER's own team-size study (1 to 10 drones, simulation): "the exploration rate is consistently improved as the number of quadrotors increases ... only minor interferences." Partition compute time *decreases* with team size. Specific times appear only in a figure. — [RACER Sec. VIII-C](https://arxiv.org/pdf/2209.08533)
- MUI-TARE: going from 2 to 3 agents reduced time by about 16% according to the authors, who call it "a diminishing return when increasing the number of agents." Table values give campus 951 to 818 s (about 14%) and garage 1665 to 1023 s (about 39%). — [arXiv:2209.10775](https://arxiv.org/pdf/2209.10775)
- Burgard 2005: with communication range near zero, coordinated and uncoordinated teams perform alike. A range of 30% of the environment diameter is sufficient to match unlimited communication. The plots cover teams of 1-20 robots and show flattening exploration-time curves as team size grows (from figure inspection; no exact values extracted). — [Burgard 2005](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/burgard05tro.pdf)

### Inferences
- With 3 drones the user is in the regime where each added drone still helps substantially, but coordination quality matters more than count. RACER-style 3-to-5 gains were only 13-21%.
- In a fixed time budget, coordination fails to add coverage when:
  - the environment is small relative to sensor range and travel time, so drones' early observations overlap
  - drones start co-located and the first allocation is poor
  - communication is too sparse to propagate explored areas
  - the space is a long corridor or tree with few independent branches, so there are fewer parallelizable regions than drones
- The large-maze 5-to-10 plateau in RACER (204 s to 192 s) fits this pattern.

### Gaps
- No source gives a general scaling law. Real-flight scaling studies with baselines were not found. All scaling numbers above are simulation.
