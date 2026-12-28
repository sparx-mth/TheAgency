# ZSON software design

ZSON searches an unfamiliar building for a named object. Its entry point is [`RPTSearchPolicy`](../sparx_agency/core/planning/object_search/policy/rpt_search_policy.py). Given a target category at reset and RGB, depth and pose at each step, it returns **one discrete action**. Habitat executes the action; it does not choose the search destination.

This describes the Qwen-based revision `b326ec7a`. It uses ASCENT’s target controller as a component, not a second agent running alongside ZSON.

## How the components interact

```mermaid
flowchart TD
    O[RGB, depth, pose] --> M[ObservedMap]
    M --> F[FrontierSearch: reachable unexplored boundaries]
    O --> V[EpisodeFrameLog: previous camera views]
    V --> S[Select and mark views for each frontier]
    F --> S
    S --> Q[Qwen: frontier probabilities]
    Q --> R[RPT*: visit order]
    M -->|travel costs| R
    R --> P[Route planner and motion tracker]
    O --> T[Target detection, memory and BLIP-2 verification]
    T -->|target approach| N[PointNav]
    T -->|search or reject| A{Policy selects one action}
    N --> A
    P --> A
    A -->|move, turn or look| O
    A -->|STOP| E[End episode]
```

## Class diagram

Read this as structure, not execution order. A hollow triangle points to a base class, a filled diamond marks the owner, and a dashed arrow means “uses”. Only selected members are shown.

```mermaid
classDiagram
    direction TB
    class _ObservedSearchPolicy {
        +reset(episode, target)
        +plan(observation)
        +notify_action(observation, action)
    }
    class RPTSearchPolicy {
        -_begin_search()
        -_plan(observation)
    }
    class FrontierSearch {
        registry
        ledger
        order
        +refresh(obs, world, on_floor)
        +score(obs, world, eligible)
        +plan(obs, world)
        +release(reason, keep_order)
    }
    class ObservedMap {
        grid
        floor_id
        +update(observation)
    }
    class CommittedRoute {
        path
        goal
        progress
        +arrived(observation)
    }
    class AscentPerception {
        +observe(obs)
    }
    class NativePipeline {
        +reset(episode)
        +step(observation)
    }
    _ObservedSearchPolicy <|-- RPTSearchPolicy
    _ObservedSearchPolicy *-- ObservedMap : mapping
    _ObservedSearchPolicy *-- CommittedRoute : route_memory
    _ObservedSearchPolicy *-- RptStarRoomSolver : solver
    RPTSearchPolicy *-- FrontierSearch : frontiers
    FrontierSearch ..> RptStarRoomSolver : visit ordering
    _ObservedSearchPolicy ..> WeightedAStarPlanner2D : path planning
    _ObservedSearchPolicy ..> KinematicFollower : tracking
    RPTSearchPolicy ..> AscentPerception : native closing adapter
    DetectionCycle <|-- AscentPerception
    AscentPerception ..> NativePipeline : target decisions
```

`RPTSearchPolicy` inherits the episode state and adds frontier management. `AscentPerception` adapts the native target controller to the `DetectionCycle` interface; `NativePipeline` is not a second search policy.

## Responsibilities and state

| Component | What it owns and decides |
|---|---|
| `_ObservedSearchPolicy` / `RPTSearchPolicy` | The episode lifecycle. `reset()` creates per-episode state; `plan()` coordinates observations and actions; `notify_action()` records the action actually taken. |
| `ObservedMap` | Accumulates depth observations using the agent pose. Supplies explored space, obstacles and the navigation cost map. |
| [`FrontierSearch`](../sparx_agency/core/planning/object_search/frontier_views/search.py) | Groups reachable boundaries into candidate nodes. A registry matches nodes across map updates; a score ledger retains evidence so every frame need not trigger a new model call. |
| [View selection](../sparx_agency/core/planning/object_search/frontier_views/selection.py) and [scoring](../sparx_agency/core/planning/object_search/frontier_views/scoring.py) | Select complementary views from the frame history, mark the frontier and ask Qwen how promising it is for this category. Qwen returns a probability, not a steering command. |
| [`RptStarRoomSolver`](../sparx_agency/core/planning/exploration/rpt_room_solver.py) | Combines probabilities and travel costs to order frontier visits by expected search cost. Despite its name, the candidates here are frontiers, not rooms. |
| `WeightedAStarPlanner2D`, [`CommittedRoute`](../sparx_agency/core/planning/object_search/route_memory.py) and `KinematicFollower` | Find a traversable path to the selected frontier, retain progress across steps and convert the route into feasible motion. Blocked movement feeds back into replanning. |
| [`AscentPerception`](../sparx_agency/core/planning/object_search/closing/ascent_handoff.py) and [`NativePipeline`](../sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/ascent_native/pipeline.py) | Maintain target evidence separately from frontier scores. The native controller handles initialization, object memory, BLIP-2 verification, PointNav approach, rejection and STOP. |

## ObservedMap — what space has the agent observed?

[`ObservedMap`](../sparx_agency/core/planning/object_search/world_model/observed_map.py) owns the episode’s occupancy evidence. `update()` projects depth samples into world coordinates using camera calibration and agent pose. Rays provide evidence of free space up to an obstacle; returns at body height provide evidence of occupancy. The map accumulates evidence across views rather than replacing it each frame. `notify_blocked()` adds evidence from failed forward motion.

The returned `OccupancyGrid2D` distinguishes **free (0)**, **occupied (100)** and **unknown (−1)** cells. Space behind a wall stays unknown until observed. Frontier search uses the free/unknown boundary; the planner uses obstacles to constrain paths. The map itself never chooses a destination or action.

**[Unit test](../tests/test_zson_observed_map.py):** A synthetic wall is 2.05 m ahead. The test checks the clear approach, the wall and unseen space beyond it. After a 180° turn, both the newly observed wall and the original wall must appear in the same world coordinates.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_zson_observed_map.py
```

### Collision feedback: `notify_blocked()`

A camera can see clear space above a low ledge that blocks the agent. The map does not detect collisions or choose a recovery action. Instead, [`_ObservedSearchPolicy.notify_blocked()`](../sparx_agency/core/planning/object_search/policy/observed_search_policy.py#L253), inherited by `RPTSearchPolicy`, tells the motion tracker about the refusal and decides whether to update the map during [closing](../sparx_agency/core/planning/object_search/policy/observed_search_policy.py#L261) or [exploration](../sparx_agency/core/planning/object_search/policy/observed_search_policy.py#L276).

```mermaid
flowchart TD
    A[Policy receives blocked forward step] --> B[Notify tracker and check for doorway scrape]
    B --> C{Scrape or exploration transition still active?}
    C -->|Yes| D[Skip obstacle marking]
    C -->|No| E[ObservedMap.notify_blocked marks intended destination]
    E --> F{Previous contact nearby on this floor?}
    F -->|No| G[Single cell can clear under later rays]
    F -->|Yes| H[Add or renew a body-wide barrier]
```

The [map callback](../sparx_agency/core/planning/object_search/world_model/observed_map.py#L128) projects one forward step along the current heading. A second contact within `repeat_bump_m` (default 0.5 m) adds a barrier perpendicular to that heading, excluding cells where the agent’s center previously stood. The exported grid keeps the barrier occupied despite clear depth rays. `sticky_bump_actions=0` keeps it for the episode; a positive value limits how long the override lasts. Expiry removes the override, not the underlying occupancy evidence.

**Collision test:** The same clear view eventually removes a single mark but cannot erase the repeated-contact barrier. The agent’s current cell remains free.

## When control changes

**Seeing a promising frontier is not the same as finding the target.** For example, Qwen may favor a doorway when searching for a chair. RPT* can still choose a closer doorway first if the trip costs less. The tracker then executes only the next motion, not the entire proposed tour.

If the target controller takes over, ZSON releases the active frontier. It can still update frontier observations without issuing exploration actions. If verification rejects the chair, search can resume on that same decision using the existing map and score history. The policy reports the action actually sent to Habitat back to both the target controller and the motion tracker.




