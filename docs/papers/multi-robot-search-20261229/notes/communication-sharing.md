# Communication-Constrained Multi-Robot Exploration: What to Share, How, and When

Scope: bandwidth-limited and lossy map sharing, compact map representations, intermittent connectivity and rendezvous, and evidence on the value of each kind of shared information (maps, poses, intents/plans, waypoints). The user's system shares occupancy patches, binary-packed poses, target claims and failed viewpoints under 150/300 B/s caps with 30% loss. [SIM] means a simulation result, [FIELD] means a real-robot or competition result.

## Q1. What methods handle bandwidth-limited or lossy communication in multi-robot exploration?

### Takeaway
There are four families of methods. (1) Compact or compressed map representations: GMMs, topological or volumetric maps, supervoxels, delta-only grid updates. (2) Learned or selective message content under a fixed message size. (3) Network-aware stacks that classify data, prioritize it, and carry it with data mules or droppable relays (SubT CoSTAR/ACHORD, CERBERUS). (4) Coordination schemes that need almost no data: positions only, pairwise space partitioning, or inference from RF signals. The SubT teams in the field consistently sent compressed submaps or keyframes over mesh radios rather than raw scans, and some (CSIRO) moved from building a network to relying on autonomy.

### Cited Findings
**Compact maps and compression**
- Corah, O'Meadhra, Goel, Michael, "Communication-Efficient Planning and Mapping for Multi-Robot Exploration in Large Environments," IEEE RA-L 4(2):1715-1721, 2019. The global map is a Gaussian mixture model with a small memory footprint, so robots can run distributed with little communication. Local occupancy grids are regenerated from the GMM by Monte Carlo ray tracing. Simulation reports efficient, complete exploration at a low communication rate. [SIM] — [CMU RI](https://www.ri.cmu.edu/publications/communication-efficient-planning-and-mapping-for-multi-robot-exploration-in-large-environments); [dblp](https://dblp.org/rec/journals/ral/CorahOGM19)
- Follow-on GMM work (O'Meadhra 2018 thesis; Goel 2024 thesis; MR-GMMExplore 2024) claims GMM maps transmit substantially less data than occupancy grids — [Goel thesis](https://www.ri.cmu.edu/app/uploads/2024/12/thesis.pdf); [MR-GMMExplore](https://nicsefc.ee.tsinghua.edu.cn/nics_file/pdf/3f18206c-0703-4ad6-9e46-1d61efbca467.pdf)
- A 2025 survey (arXiv 2503.07278) splits cooperative exploration into localization/mapping, planning and communication. It names compact map representations as a main answer to limited communication and reports that topological and GMM maps cut overhead significantly compared with dense occupancy grids — [arXiv 2503.07278](https://arxiv.org/html/2503.07278v1)
- Decentralized topological mapping (CTU, ECMR 2021): the topological map's small memory footprint lets robots share it even over low-bandwidth links — [ECMR 2021 PDF](https://comrob.fel.cvut.cz/papers/ecmr21topo.pdf)
- Petrlik et al., "UAVs Beneath the Surface: Cooperative Autonomy for Subterranean Search and Rescue in DARPA SubT," Field Robotics 3(1):1-68, 2023. The team built LTVMap, a compressed topological-volumetric map, for cooperation over low-bandwidth links, alongside SphereMap for planning and FacetMap for coverage. They placed 2nd in the SubT Virtual Track and also flew physical UAVs. [FIELD+SIM] — [arXiv 2206.08185](https://arxiv.org/abs/2206.08185)
- Heterogeneous 3D exploration framework (arXiv 2604.23693, 2026). Robots exchange point clouds only for the initial registration, then exchange poses continuously. The map is reduced to supervoxels for low-bandwidth sharing. The communication evaluation counts poses, maps, paths and routes separately. — [arXiv 2604.23693](https://arxiv.org/html/2604.23693v1)

**Learned or selective messages**
- Ma, Liang, Cao, Tan, Sartoretti, "Privileged Reinforcement and Communication Learning for Distributed, Bandwidth-limited Multi-robot Exploration," DARS 2024 (arXiv 2407.20203). Each robot compresses the most salient parts of its belief into a fixed-size message. This cuts communication by up to two orders of magnitude (up to 99.2%) for a marginal 2.4% increase in travel distance. The authors note that without accurate map sharing, robots cannot confirm whether others have already explored an area. [SIM] — [arXiv 2407.20203](https://arxiv.org/abs/2407.20203)

**Network-aware stacks (DARPA SubT)**
- Saboia et al., "ACHORD: Communication-Aware Multi-Robot Coordination with Intermittent Connectivity," IEEE RA-L 2022 (arXiv 2206.02245), CoSTAR/JPL. The network architecture and high-level decision-making are designed together. The stack classifies data and uses dedicated protocols to meet QoS needs, prioritizes bandwidth, and exposes low-layer link metrics to the autonomy so robots can map and extend the network with droppable radios. It was tested within NeBula with up to 6 robots and 13 relay nodes, including the SubT Finals course. The authors conclude that data stratification and flow control improve bandwidth use. [FIELD] — [arXiv 2206.02245](https://arxiv.org/abs/2206.02245); [Caltech](https://resolver.caltech.edu/CaltechAUTHORS:20220728-729444000)
- CoSTAR NeBula (arXiv 2103.11470). The predecessor stack, CHORD, runs ROS 2 over the mesh and uses QoS to guarantee delivery of priority data over low-bandwidth links. The team treats bandwidth as "a shared, limited, and temporary resource." Drop locations for comm nodes come from the 3D map, data routes, SNR and estimated bandwidth. Robots without a route to base either return to range or hand their data to another robot heading back (data muling). [FIELD] — [NeBula arXiv 2103.11470](https://arxiv.org/pdf/2103.11470)
- Tranzatto et al., CERBERUS (winner of the SubT Finals; Field Robotics 2022/2024; Science Robotics 2022). The team used an ad hoc mesh (WiFi plus Gigabit fiber, B.A.T.M.A.N. routing) with comm modules that ANYmal robots dropped on the way. Each robot sent visual-inertial factor graphs with subsampled, compressed LiDAR, building submaps onboard to cut robot-to-server bandwidth. Image streaming was limited to one robot at a time. [FIELD] — [arXiv 2207.04914](https://arxiv.org/abs/2207.04914); [Science Robotics](https://www.science.org/doi/10.1126/scirobotics.abp9742); [arXiv 2201.07067](https://arxiv.org/abs/2201.07067)
- CSIRO Data61 (Hudson et al., arXiv 2104.09053). Each agent shares SLAM frames peer to peer and builds its own global map from whatever subset of frames it has received (decentralized multi-agent SLAM on every platform, UAVs included). After early circuits the team moved from building a pervasive comms network to relying on multi-agent autonomy. They tied for the top score (23) at the Finals and placed 2nd on the tie-breaker. [FIELD] — [arXiv 2104.09053](https://arxiv.org/abs/2104.09053); [arXiv 2302.13230](https://arxiv.org/pdf/2302.13230)

**Near-zero-data coordination**
- Zhou, Xu, Shen, "RACER: Rapid Collaborative Exploration with a Decentralized Multi-UAV System," IEEE T-RO 39(3):1816-1835, 2023. Unknown space is split online into hgrid cells, and UAVs coordinate pairwise with nearby peers over asynchronous, limited links. A CVRP formulation balances workload. RACER completes exploration significantly faster than centralized and decentralized baselines and holds up more consistently under restricted communication. The authors report the first fully decentralized real-world multi-UAV collaborative exploration. [SIM+FIELD] — [arXiv 2209.08533](https://arxiv.org/abs/2209.08533)
- WiSER-X (Jadhav, Behari et al., arXiv 2412.19876, rev. Dec 2025). Fully decentralized exploration that infers relative positions from wireless signals instead of exchanging data. — [arXiv 2412.19876](https://arxiv.org/html/2412.19876v2)

### Inferences
- The user's design (delta occupancy patches, binary-packed poses, small claim messages) matches the "share changes, compress, prioritize" pattern used by Bayer & Faigl and the SubT teams. A clear priority order (claims and poses before map patches) mirrors ACHORD's data stratification and is the best-supported design choice in this literature.
- At 150-300 B/s, raw occupancy patches are about two orders of magnitude over budget compared with what compressed grid deltas actually needed in comparable work (about 23.5 kB/s, see Q4). Compact representations (topological graphs, frontier lists, coarse explored-cell bitmaps) are the literature's answer when grids do not fit.

### Gaps
- I could not get ACHORD's quantitative prioritization results or its data-class taxonomy (full PDF not retrieved).
- Team Explorer's (CMU/OSU) communication design and bandwidth figures were not found in this pass.
- No numeric Corah 2019 bitrate in hand (abstract only).

## Q2. What do ablations show about sharing maps vs poses vs intents/plans? Does sharing reduce overlap without raising coverage in fixed time?

### Takeaway
The cleanest data-type ablation found is Bayer & Faigl (CTU, Autonomous Robots, 2025/26). Exploration performance tracks bandwidth used. The best methods share maps, waypoints and positions. Positions only (about 65 B/s) beats no sharing and beats one map-sharing method (ETSP with map updates), but trails full sharing. When localization drift exceeds about 1.5%, sharing positions does worse than not sharing at all. Learned compression keeps about 97.6% of performance at about 1% of the traffic. I found no study that cleanly isolates "intents/claims" or "failed viewpoints" as a separate channel with numbers. I also found no explicit result that sharing reduces overlap while leaving fixed-time coverage unchanged.

### Cited Findings
- Bayer & Faigl, "Decentralized Multi-robot Exploration under Low-bandwidth Communications," Autonomous Robots (Springer, DOI 10.1007/s10514-025-10234-3; CTU PDF filename says "auro26"). [SIM: 5 large simulated subterranean worlds; FIELD: 3 Spot quadrupeds outdoors] — [Springer](https://link.springer.com/article/10.1007/s10514-025-10234-3); [CTU PDF](https://comrob.fel.cvut.cz/papers/auro26mre.pdf)
  - They compared 12 strategies by data shared (their Table 2). Maps + waypoints + positions (MTSP, MinPos, Hungarian) use 23.6 kB/s. Maps + waypoints (Closest, TSP, ETSP) use 23.5 kB/s. Maps + positions (CRSR) uses 23.5 kB/s. Positions only (proposed Cross-rank CRTSP/CRESR) uses 0.1 kB/s. No-sharing baselines use 0.
  - Conclusion: "performance of the methods is strongly related to the communication bandwidth used". The three best methods share all three data types. Cross-rank performed worse than those but "performs best when the bandwidth is limited to only sharing the robots' positions". It also beats no-sharing greedy (Closest), and it beats ETSP with map updates while using less bandwidth.
  - Distances computed from shared maps (CRSR) beat Euclidean approximations (CRESR). The authors frame this as the map's value: it turns waypoint distances into true path lengths. The gap is large in cluttered tunnels and small in open areas.
  - Localization drift. Position-sharing methods slow down above 0.5% drift and fall below independent exploration above about 1.5% (about 10 m absolute error after about 560 m traveled). The authors argue map sharing would also suffer from map-merge inconsistencies and that "methods that share less data should be preferred for missions with a high localization error".
  - Field test: 575 s, 1 Hz position broadcast, only about 25% of position packets received (pairwise loss 47-91%), yet coordination still worked.
- Ma et al., DARS 2024: learned fixed-size messages cut communication by up to 99.2% at a 2.4% travel-distance penalty versus full sharing. In other words, most of the value of a map can be sent as a small amount of salient content. [SIM] — [arXiv 2407.20203](https://arxiv.org/abs/2407.20203)
- Jamwal, Chebrolu, Kalyanakrishnan, "Decentralized Multi-Robot Exploration with Probabilistic Peer Intent and Multi-hop Plan Propagation," arXiv 2609.22726, Sep 2026. This builds on DMCE, which shares sequences of planned waypoints (intent) within range. Peer trajectories become a continuous spatial field of predicted intent that feeds into MCTS, and plans propagate over multiple hops. The abstract says each component can improve exploration, with benefits that depend on environment structure and team size (numbers not retrieved). [SIM + 3 real robots] — [arXiv 2609.22726](https://arxiv.org/abs/2609.22726)
- Multi-agent pathfinding on shared exploration maps (arXiv 2503.22162): removing the shared exploration map substantially lowers success rates, and step-count differences narrow as agent count grows. Note this is a grid-MAPF setting, not robot exploration. [SIM] — [arXiv 2503.22162](https://arxiv.org/pdf/2503.22162)
- In the 2026 heterogeneous framework (arXiv 2604.23693), point clouds are shared once for registration and only poses afterward, with supervoxel maps for task assignment. This is a design that treats poses as the steady-state channel. — [arXiv 2604.23693](https://arxiv.org/html/2604.23693v1)
- Classic framing (Freiburg lecture notes after Burgard et al.): implicit coordination comes from a shared map, explicit coordination from assigning frontier targets. Explicit assignment exists to stop robots converging on the same targets. — [Freiburg slides](http://ais.informatik.uni-freiburg.de/teaching/ss19/robotics/slides/20-mrexplore.pdf)

### Inferences
- How this maps onto the user's arms:
  - "poses only" corresponds to Bayer's CRTSP/CRESR. Expect it to beat no sharing but trail full sharing, especially in cluttered streets where Euclidean distance misjudges path length.
  - "no maps" keeps poses and intents. In Bayer, the waypoint and map channels together explain the gap between positions only and the best methods. Target claims are the closest analogue of the shared waypoints in Hungarian and MinPos.
  - "no intents" corresponds to Closest/TSP with maps (implicit coordination). In Bayer these trail the explicit-assignment methods (Hungarian, MTSP, MinPos), which suggests intents add value on top of maps.
  - Bandwidth caps and loss: Bayer shows positions-only coordination survives more than 50% loss in the field. The 150-300 B/s regime lines up with their about 100 B/s motivating radio.
- Why overlap can fall while coverage stays flat in fixed time: with few robots in a large space, each robot rarely runs out of fresh frontier inside the window. Sharing then mostly removes duplicate visits, which shows up as less overlap, without raising area per unit time until the space starts to saturate. This is my inference; no source states it as a finding.
- Bayer's drift result is a caution for the user. If simulated pose noise or drift is large, sharing poses and patches can hurt, so drift should be controlled when reading the sharing arms.

### Gaps
- No paper found ablates "failed viewpoints" (negative information) as its own channel. In object-search terms this is close to sharing "searched, nothing found" regions, but I found no quantified study.
- No paper found isolates intent or claim sharing with numeric overlap results. The numbers for PPI/DMCE were not retrieved.
- No source explicitly reports "less overlap but equal fixed-time coverage." This remains an inference.

## Q3. How are connectivity maintenance, rendezvous and return-to-communicate designed, and when are they worth it?

### Takeaway
The spectrum runs from continuous connectivity (efficient coordination, poor reach) through recurrent or periodic connectivity and planned rendezvous to fully opportunistic sharing plus data mules. Results consistently show that rigid schemes (always connected, full rendezvous, periodic return to base) waste travel. Adaptive or opportunistic schemes, such as communicating where the signal is predicted good or scheduling rendezvous for sub-teams, win, with up to about 50% savings in simulation. SubT field teams relied on droppable relays plus data muling, and CSIRO deliberately leaned on autonomy instead of network coverage.

### Cited Findings
- Banfi, Quattrini Li, Rekleitis, Amigoni, Basilico, "Strategies for coordinated multirobot exploration with recurrent connectivity constraints," Autonomous Robots 42(4):875-894, 2018. Robots must reconnect to base only when making new observations, and plans are computed asynchronously for groups of robots. Loose connectivity constraints let robots explore more efficiently but reduce situational awareness at the base station. — [PDF](https://www.cs.dartmouth.edu/~rlab/publications/banfi2018auro.pdf); [dblp](https://dblp.org/rec/journals/arobots/BanfiLRAB18)
- Amigoni et al. DARS 2018 adds online learning of communication maps to the recurrent-connectivity system — [PDF](https://www.cs.dartmouth.edu/~rlab/publications/amigoni2018dars.pdf)
- Amigoni, Banfi, Basilico, "Multirobot Exploration of Communication-Restricted Environments: A Survey," IEEE Intelligent Systems, 2017. Taxonomy of communication-restricted exploration — [ResearchGate](https://www.researchgate.net/publication/322691000_Multirobot_Exploration_of_Communication-Restricted_Environments_A_Survey)
- da Silva, Chaimowicz, Silva, Hsieh, "Communication-Constrained Multi-Robot Exploration with Intermittent Rendezvous," arXiv 2309.13494 (v6, 2024). Rendezvous are scheduled as a Job Shop Scheduling Problem to cut waiting time, inside a DEC-POMDP. Robots share maps and relative poses opportunistically or at rendezvous, then pick the next rendezvous for the sub-team. This is more efficient than relays or intermittent contact with a base station. [SIM + ROS PoC] — [arXiv 2309.13494](https://arxiv.org/abs/2309.13494)
- Achey, Crockett, Heckman, Hayes, "RF-Modulated Adaptive Communication Improves Multi-Agent Robotic Exploration," arXiv 2602.12074, 2026. ART picks transmit locations from predicted signal strength and payload size. Over 480 simulations in three cave-like worlds it beat full-rendezvous and minimum-signal heuristics, with up to 58% less distance traveled and up to 52% faster exploration. [SIM] — [arXiv 2602.12074](https://arxiv.org/abs/2602.12074)
- Cesare, Skeele, Yoo, Zhang, Hollinger, "Multi-UAV Exploration with Limited Communication and Battery," ICRA 2015. Each UAV runs an explore / meet / sacrifice / relay state machine. "Meet" returns to the last known comm point. "Relay" lands the UAV as a static node. "Sacrifice" keeps exploring without regard to battery. Reports more explored area than frontier-based exploration, with parts demonstrated on 2 quadcopters indoors. [SIM + partial FIELD] — [record](https://typeset.io/pdf/multi-uav-exploration-with-limited-communication-and-battery-1iqn1ktx2u.pdf)
- Meeting-Merging-Mission (arXiv 2109.07764): a coordination framework for large-scale communication-limited exploration built around meeting and map merging — [arXiv 2109.07764](https://arxiv.org/pdf/2109.07764)
- In the field, CoSTAR used data muling and return-to-range plus SNR- and bandwidth-aware drops of comm nodes — [NeBula](https://arxiv.org/pdf/2103.11470). CERBERUS had robots carry and drop mesh nodes, on human command — [arXiv 2207.04914](https://arxiv.org/abs/2207.04914). CTU MRS UAVs used landed UAVs and breadcrumbs as the network and returned to it as flight time ran low — [arXiv 2206.08185](https://arxiv.org/abs/2206.08185). CSIRO shifted from pervasive comms to autonomy — [arXiv 2104.09053](https://arxiv.org/abs/2104.09053)

### Inferences
- A rendezvous or return-to-communicate behavior pays off mainly when (a) information has to reach a base or operator (for example, reporting a found target) or (b) duplicate work is expensive compared with the detour. For pure coverage between peers in an open outdoor area with a usable mesh, opportunistic sharing plus claims is usually enough. RACER and Cross-rank both work without planned meetings.
- For a found-target event, a short high-priority message (claim or detection) relayed hop by hop is the analogue of ACHORD's priority class and needs no rendezvous.

### Gaps
- Quantitative continuous-versus-recurrent comparisons from Banfi et al. 2018 were not retrieved.
- No outdoor small-UAV study was found that quantifies rendezvous benefit at sub-kB/s rates.

## Q4. What bandwidth figures and message rates are realistic for small robot or UAV teams?

### Takeaway
Reported figures span about 5 orders of magnitude. Long-range sub-GHz links (868/915 MHz) give about 100 B/s with more than 50% loss underground or outdoors. Compressed occupancy-delta sharing needed about 23.5 kB/s for robots at 1.2 m/s. SubT WiFi meshes reached about 200 Mbps next to a node, with submap traffic of 6-9 MB/s. The user's 150-300 B/s caps sit in the LoRa-class regime, where the literature says only poses, waypoints or claims fit and grid maps do not.

### Cited Findings
- Bayer & Faigl (Autonomous Robots 2025/26), all from their Table 2 and Section 5.1 [SIM numbers; FIELD radio]:
  - Motivating radios are 868/915 MHz modules able to broadcast "just a hundred bytes per second".
  - A position message is 3 floats plus 1 B ID = 13 B, so 65 B/s at 5 Hz; the field test ran at 1 Hz.
  - Waypoint-set deltas average about 66 B/s.
  - Compressed map deltas (traversable cells and changes only) average 23.5 kB/s. This rate is bounded by robot speed (1.2 m/s) and sensor range, not by total map size.
  - Field pairwise packet loss ranged 47-91%, and about 25% of position data was received.
  - — [CTU PDF](https://comrob.fel.cvut.cz/papers/auro26mre.pdf)
- The same paper cites prior map-sharing work over a 37.5 kB/s network that used at least 4.1 kB/s, already more than the low-bandwidth target — [CTU PDF](https://comrob.fel.cvut.cz/papers/auro26mre.pdf)
- CERBERUS: about 200 Mbps maximum near the first comm module; submap transmission traffic reached 6-9 MB/s [FIELD] — [arXiv 2207.04914](https://arxiv.org/abs/2207.04914)
- Kimera-Multi resilience study (arXiv 2304.04362): replay on robots over a 2.4 GHz wireless network with simulated 90 s disconnections, up to 8 robots and 8 km — [arXiv 2304.04362](https://arxiv.org/abs/2304.04362)
- Lajoie et al., Swarm-SLAM planetary-analogue field study (arXiv 2601.21063, 2026): 3 robots on an ad hoc network, with released throughput and latency data. The retrieved table shows pairwise throughput "0.93 Kbps" but the column labeling is inconsistent, so treat that figure as unverified. [FIELD] — [arXiv 2601.21063](https://arxiv.org/html/2601.21063v1)

### Inferences
- At 150 B/s with 30% loss, a 13-16 B packed pose at 1-2 Hz per robot plus occasional claims of tens of bytes fits a team of about 3-5 robots. Occupancy patches fit only if they are heavily delta-coded and coarse, or sent opportunistically when the link is good. That points to prioritizing poses and claims over patches, as the user's "lean" arm presumably does.
- Bayer's speed scaling applies to UAVs. Map-delta bandwidth and the needed position rate grow with speed, and Cross-rank degrades if robots move more than 5x faster or positions arrive below 1 Hz. Fast UAVs therefore need proportionally higher pose rates or claim-based coordination.

### Gaps
- I found no authoritative per-link throughput figures for common small-UAV mesh radios (for example Doodle, Silvus, Rajant, ESP-NOW, WiFi mesh) in a peer-reviewed exploration paper in this pass.
- Team Explorer's and CSIRO's measured link rates were not found.
