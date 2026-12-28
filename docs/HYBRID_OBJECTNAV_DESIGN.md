# Hybrid ObjectNav (ZSON) — software design

MP3D validation, revision `b326ec7a`. **Our RPT* planner decides where to search. Native ASCENT decides whether to pursue a target and when to stop.** Only one action reaches Habitat per step.

| Component | Responsibility and output |
|---|---|
| Habitat and benchmark runner | Supply the target category, RGB, depth and pose. Execute actions, record traces and compute success and SPL. |
| ASCENT perception and memory | D-FINE-X and GroundingDINO detect objects. MobileSAM masks and depth locate them in 3D. ASCENT retains candidate locations across frames. |
| ASCENT verification and closing | Use the previous frame’s whole-image BLIP-2 score as verification evidence. PointNav approaches a remembered target; ASCENT handles rejection, timeouts and STOP. |
| Exploration map and VLM | Cluster frontiers (boundaries between known and unexplored space), select representative views and score them for the requested category. |
| RPT* and Hybrid A* | RPT* uses frontier scores and travel costs to order visits. Hybrid A* plans a route to the selected frontier; the tracker converts it into a movement action. |

## How control changes hands

1. ASCENT processes each observation first. It keeps control during initialization and target approach.
2. When ASCENT requests exploration, the adapter reserves an action slot. If no native override replaces it, RPT* supplies the next action. A rejected target can return control to search **on the same step**.
3. The adapter records the actual action in ASCENT’s history. Habitat executes it and returns the next observation. The loop ends on STOP or the episode limit.

Unlike standalone ASCENT, this configuration delegates exploratory stair decisions to RPT*, which avoids stairs. A target on another floor can therefore remain undiscovered.

**Source:** [Action handoff](../sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/ascent_native/pipeline.py) · [Search policy](../sparx_agency/core/planning/object_search/) · [MP3D runner](../sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/README.md)
