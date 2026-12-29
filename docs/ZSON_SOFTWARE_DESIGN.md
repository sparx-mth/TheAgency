# ZSON software design

ZSON searches an unfamiliar building for a named object. Given a target at reset and RGB, depth and pose at each step, `RPTSearchPolicy.plan()` returns a **navigation command**. The agent converts it to a discrete action for Habitat. Habitat executes the action; it does not choose the search destination.

This describes the algorithm from `b326ec7a` using the current branch’s package layout and configurable vision-language model (VLM). ASCENT’s target controller is a component, not a second agent running alongside ZSON.

## How the components interact

```mermaid
flowchart TD
    O[RGB, depth, pose] --> M[ObservedMap]
    M --> F[FrontierSearch: reachable unexplored boundaries]
    O --> V[EpisodeFrameLog: previous camera views]
    V --> S[Select and mark views for each frontier]
    F --> S
    S --> Q[VLM: frontier probabilities]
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
        +plan(observation) NavigationCommand
        +filter_action(observation, action)
        +notify_action(observation, action)
        +notify_blocked(observation)
        #_plan(observation)
        #_navigate(observation, world, goal, kind)
    }
    class RPTSearchPolicy {
        #_begin_search()
        #_plan(observation)
        #_observe_search(observation, world)
        #_search(observation, world, confirmed)
        #_explore(observation, world)
        +filter_action(observation, action)
        +episode_info() dict
    }
    class FrontierSearch {
        registry
        ledger
        nodes
        scores
        target
        order
        order_bids
        +refresh(obs, world, on_floor)
        +score(obs, world, eligible)
        +plan(obs, world)
        +release(reason, keep_order)
    }
    class ObservedMap {
        grid
        floor_id
        +update(observation)
        +notify_blocked(observation, forward_step_m)
        +diagnostics()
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
    _ObservedSearchPolicy <|-- LegacyRoomSearchPolicy
    _ObservedSearchPolicy ..> NavigationCommand : returns
    _ObservedSearchPolicy *-- SpawnFloorGuard : floor_guard
    RPTSearchPolicy *-- GeometricFallback : fallback
    RPTSearchPolicy --> EpisodeFrameLog : frame_log
    _ObservedSearchPolicy *-- ObservedMap : mapping
    _ObservedSearchPolicy *-- CommittedRoute : route_memory
    _ObservedSearchPolicy *-- RptStarRoomSolver : solver
    RPTSearchPolicy *-- FrontierSearch : frontiers
    class VisualReasoner {
        <<interface>>
        +chat_json(system, user, image_jpeg)
    }
    RPTSearchPolicy --> VisualReasoner : vlm_client
    VerifiedLLMClient ..|> VisualReasoner
    ReplayClient ..|> VisualReasoner
    ReplayClient --> LLMAnswerStore : read only
    VerifiedClient <|-- VerifiedLLMClient
    VerifiedClient --> LLMClient : wraps
    LLMClient --> ModelBackend : delegates
    FrontierSearch *-- ScoreLedger : scoring evidence
    class ScoreLedger {
        +observe(step, node_ids)
        +pending()
        +due(views)
        +mark_scored(node_id, step, frames)
        +upgradable()
        +retire(node_id, born, step, why)
    }
    class NodeScore {
        state
        frames
        scored_step
        visited_step
        history
    }
    ScoreLedger *-- NodeScore : one per frontier ID
    class AnchoredRegistry {
        next_id
        floors
        by_id
        retirements
        +update(world, clusters, floor_id, step, here, arrival)
    }
    FrontierSearch *-- AnchoredRegistry : non-legacy registry
    AnchoredRegistry *-- Floor : per-floor history
    Floor *-- Track : frontier identities
    AnchoredRegistry ..> FrontierCluster : input per observation
    AnchoredRegistry ..> FrontierNode : returns current nodes
    AnchoredRegistry --> Track : indexes by ID
    Track --> FrontierNode : birth
    FrontierSearch ..> EpisodeFrameLog : previous views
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
| [`FrontierSearch`](../sparx_agency/core/planning/object_search/frontier_search/search.py) | Groups reachable boundaries into candidate nodes. A registry matches nodes across map updates; a score ledger retains evidence so every frame need not trigger a new model call. |
| [View selection](../sparx_agency/core/planning/object_search/frontier_views/selection.py) and [scoring](../sparx_agency/core/planning/object_search/frontier_views/scoring.py) | Select complementary views, mark the frontier and ask the VLM for a category probability, not a steering command. |
| [`RptStarRoomSolver`](../sparx_agency/core/planning/exploration/rpt_room_solver.py) | Combines probabilities and travel costs to order frontier visits by expected search cost. Despite its name, the candidates here are frontiers, not rooms. |
| `WeightedAStarPlanner2D`, [`CommittedRoute`](../sparx_agency/core/planning/object_search/route_memory.py) and `KinematicFollower` | Find a traversable path to the selected frontier, retain progress across steps and convert the route into feasible motion. Blocked movement feeds back into replanning. |
| [`AscentPerception`](../sparx_agency/core/planning/object_search/closing/ascent_handoff.py) and [`NativePipeline`](../sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/ascent_native/pipeline.py) | Maintain target evidence separately from frontier scores. The native controller handles initialization, object memory, BLIP-2 verification, PointNav approach, rejection and STOP. |

## VLM interface and factory

The planning code depends on [`VisualReasoner`](../sparx_agency/core/inference/interfaces.py), not a specific model. Its `chat_json()` accepts system instructions, a user prompt and a JPEG, and returns a JSON object. The frontier scorer combines one to three marked views into one JPEG and validates a numeric `probability` in [0, 1]. A different model must support this image and response contract. Native target verification is independent.

At startup, the [policy factory](../sparx_agency/tasks/planning/objnav_benchmark_runtime/policy_factory.py) passes configuration to [`create_vlm()`](../sparx_agency/tasks/planning/objnav_benchmark_runtime/services/llm.py), checks the returned adapter’s identity, probes an image prompt and injects it into `RPTSearchPolicy`. No model selection occurs inside the exploration loop.

| Setting | Responsibility |
|---|---|
| `LLM_MODEL` | Select a model already provisioned on the inference server. The server loads its weights. |
| `LLM_BACKEND` | Select the transport: `ollama`, `openai` or `openai-compat`. |
| `VLM_MODEL_DIGEST` | Optionally require an exact server-reported model digest. A missing or different digest fails the startup check. Without a pin, a model name alone does not guarantee identical weights. |

### Inference package

The **model** identifies the weights served. The **backend** determines how to communicate with the server. Changing models on the same protocol does not require a new backend.

```mermaid
classDiagram
    class ModelBackend {
        <<interface>>
        +complete()
        +health()
        +ping()
        +check_vision()
        +cache_options()
    }
    VerifiedClient --> LLMClient : checks before forwarding
    LLMClient --> LLMConfig : route settings
    LLMClient --> LLMAnswerStore : optional replay
    LLMClient --> ModelBackend : complete
    ModelBackend <|.. OllamaBackend
    ModelBackend <|.. OpenAIBackend
    HttpBackend <|-- OllamaBackend
    HttpBackend <|-- OpenAIBackend
    HttpBackend --> HttpTransport : requests
    OllamaBackend --> ExclusiveColdStart : optional lock
```

1. **Construct:** [`create_client()`](../sparx_agency/core/inference/factory.py) builds a transport, selects a backend and injects it into `LLMClient`. Both OpenAI protocol names use the same adapter. Direct construction remains available for legacy callers and test doubles.
2. **Verify:** [`VerifiedClient`](../sparx_agency/core/inference/verified_client.py) checks provisioned model identities before forwarding prompts. The benchmark wrapper adds task-specific image and room probes; the inference package does not import navigation code.
3. **Prompt:** [`LLMClient`](../sparx_agency/core/inference/llm_client.py) selects the model route, handles replay, validates answers before caching and parses JSON. On a replay hit it skips completion, not the wrapper’s identity check.
4. **Send:** [Ollama](../sparx_agency/core/inference/backends/ollama_backend.py) uses `/api/chat`; [OpenAI-compatible](../sparx_agency/core/inference/backends/openai_backend.py) uses `/chat/completions`. Each builds its own image payload and decodes its response. [HttpTransport](../sparx_agency/core/inference/backends/http_transport.py) handles authentication and retries a failed completion once, except on timeout.

For example, the same marked doorway JPEG travels in an `images` array with Ollama and as a data URL with OpenAI-compatible servers. Neither the frontier scorer nor the ledger needs to know which representation was used. [Offline tests](../tests/test_zson_inference.py) cover both formats and the shared services.

### Strict replay for regression tests

[`ReplayClient`](../sparx_agency/core/inference/replay_client.py) implements the single-JPEG `VisualReasoner` contract without a model server. Unlike the normal answer cache, a miss never falls through to inference. `create_replay()` reads the original `run.json`, selects its recorded answer directory and checks model and backend identity. `VLM_MODEL_DIGEST`, if provided to the launcher, must match the source manifest. The digest is a provenance check, not part of the historical shard key.

Use [`mp3d.replay_run`](../sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/replay_run.py) instead of `mp3d.run` with `--reference-run /path/to/parent/run.json`, the same episode, model configuration and seed, and a fresh output directory. Unset `LLM_ANSWERS_RECORD` and `LLM_ANSWERS_REPLAY`. This is a single-process diagnostic, not a publishable benchmark. Habitat and the target stack still run normally.

For F7, the episode scope, prompts, JPEG fingerprint and backend-specific generation parameters must reproduce the recorded key. A hit returns the original JSON; a miss or invalid probability raises a fatal diagnostic error. Matching is by key, not call order. Compare the step traces separately to detect skipped or reordered requests. [Offline tests](../tests/test_zson_replay_client.py) disable HTTP session construction during replay.

## Policy package

The [package entry point](../sparx_agency/core/planning/object_search/policy/__init__.py) preserves existing imports. The two classes below form **one policy instance**, not two agents that exchange commands. The legacy room policy is a separate subclass, not part of the RPT frontier loop.

### Policy sequence — one navigation step

After `reset(episode, target)` and initialization, the agent repeats this interaction for each new observation. The diagram shows two common paths, omitting recovery and fallback.

```mermaid
sequenceDiagram
    participant A as Agent
    participant P as RPTSearchPolicy
    participant C as Target closing
    participant M as ObservedMap
    participant F as FrontierSearch
    A->>P: plan(observation)
    P->>C: observe(observation)
    P->>M: update(observation)
    M-->>P: Occupancy grid
    P->>F: refresh(observation, world)
    alt Target closing active
        P->>F: release(target_closing)
        P->>C: plan(observation, world)
        C-->>P: Approach or STOP command
    else Exploring a reachable frontier
        P->>F: plan(observation, world)
        F-->>P: Route command
    end
    P-->>A: NavigationCommand
    A->>A: Convert command to discrete action
    A->>P: filter_action(observation, action)
    P-->>A: Selected action
    A->>P: notify_action(observation, selected action)
    opt Forward movement refused by Habitat
        A->>P: notify_blocked(observation)
    end
```

### `_ObservedSearchPolicy` — shared episode lifecycle

The [base class](../sparx_agency/core/planning/object_search/policy/observed_search_policy.py) controls **when** observations become decisions and how execution feedback changes state.

1. **Reset:** Create fresh mapping, solver, planners and route memory. Call the subclass’s `_begin_search()` to initialize search-specific state. Reset action and decision counters.
2. **Plan:** For a new step, delegate to `_plan()`, apply camera control when appropriate and cache the command. A repeated request for the same step returns that command without repeating perception or planning.
3. **Coordinate:** The shared `_plan()` logs the frame, runs perception and checks target closing. During takeover it still updates the map and invokes `_observe_search()`, but closing supplies the command. Otherwise, building commitments and camera inspections can take priority over `_search()`.
4. **Record execution:** `notify_action()` tells the tracker and native actor which action was issued. Duplicate notifications are ignored; older steps are rejected. `notify_blocked()` handles refused movement separately, so planning a forward step is not treated as proof of movement.

**Tests:** The first two [policy tests](../tests/test_zson_policy.py) exercise the inherited methods through a concrete RPT instance. They check command reuse within a step, replanning on the next step, and duplicate or out-of-order action notifications.

### `RPTSearchPolicy` — visual frontier exploration

The [RPT subclass](../sparx_agency/core/planning/object_search/policy/rpt_search_policy.py) controls **where to search** when the shared lifecycle gives exploration the next decision.

- **Initialize:** `_begin_search()` creates `FrontierSearch` and per-floor retirement history. A floor change releases the current route and restores that floor’s retired destinations.
- **Observe:** `_plan()` converts saturated depth to infinity before calling the base implementation. `_observe_search()` refreshes frontier observations even during closing. It releases the exploration target during takeover; otherwise it can score candidates during warm-up.
- **Choose:** `_search()` continues an active frontier or glance before seeking a new route. `_explore()` asks `FrontierSearch` for a command first. Only a missing command triggers geometric fallback. A fallback hold can trigger a closing last resort or an exploration STOP, depending on configuration.
- **Filter and report:** `filter_action()` leaves native closing actions unchanged but checks ordinary forward motion against the observed floor guard. `episode_info()` collects component diagnostics alongside solver records, warm-up and execution counters.

**Tests:** The other two policy tests verify that closing refreshes and releases the frontier without scoring, and that an available frontier command takes precedence over fallback.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_zson_policy.py
```

## Frontier packages

| Package | Responsibility |
|---|---|
| [exploration/frontier](../sparx_agency/core/planning/exploration/frontier/) | Extract and group boundary cells, choose passable representatives and track identities by floor. No object-search or inference imports. |
| [object_search/frontier_search](../sparx_agency/core/planning/object_search/frontier_search/) | Coordinate observations, scoring eligibility, visit ordering and requests for navigation. |
| [object_search/frontier_views](../sparx_agency/core/planning/object_search/frontier_views/) | Evaluate visibility, select images, mark views and prompt the visual reasoner. |

[`frontier_clusters()`](../sparx_agency/core/planning/exploration/frontier/extraction.py) produces a `FrontierCluster` for each retained boundary group. A cluster is **input**, not a registry member. Each `Floor` owns persistent `Track` objects. `AnchoredRegistry.by_id` indexes those same objects rather than storing a second copy. Each track retains its original `FrontierNode`, even when the current node changes. [Package tests](../tests/test_zson_frontier_packages.py) exercise this path without a VLM.

## FrontierSearch — which unexplored boundary should we visit?

[`FrontierSearch`](../sparx_agency/core/planning/object_search/frontier_search/search.py) turns reachable boundaries between observed free space and unknown space into exploration goals. Its `target` is a **frontier node**, not the object being sought. It requests routes from the policy rather than steering the agent itself.

| Method | Responsibility |
|---|---|
| `refresh()` | Extract reachable frontiers using the observed map, sight overlay and travel costs. Match nodes across frames using the registry. In anchored mode, suspend tracking during floor transitions rather than interpreting a frozen map as evidence of disappearance. |
| `score()` | Use `ScoreLedger` to select pending or upgradable nodes. Choose views from recorded frames and ask the VLM for probabilities when evidence is due. Scoring does not issue motion commands. |
| `plan()` | Try the active leg first. Otherwise exclude the failed leg, score eligible candidates and retain only scored nodes. Reuse a compatible order or ask RPT* for a new one when bids or model calls change. |
| `release()` | Drop the active node. Clear route memory only if its tag matches `frontier/<current ID>`. Discard the tour and bids unless `keep_order=True`; retain visual scores. |

### Walkthrough: looking for a chair through two doorways

```text
┌──────────────┐       ┌──────────────┐
│              │       │              │
│   Unknown    │       │   Unknown    │
│   Room A     │       │   Room B     │
│              │       │              │
└─────   ──────┴───────┴─────   ──────┘
      F7                     F12
       ↑                      ↑
       └────── 🤖 ────────────┘
           Known hallway
```

*F7 and F12 are frontier nodes 7 and 12. The arrows show two possible destinations, not a planned route.*

Imagine the robot in a hallway. It has mapped the floor up to two open doorways, but not the rooms beyond them. **The frontier is the edge of known floor, not the doorway itself.** Several neighboring edge cells form a cluster. The robot needs one reachable place to walk to, not a separate trip to every cell.

Suppose the registry assigns IDs **7** and **12** to the two candidates. These IDs let the robot recognize a candidate again after moving, even if its visible outline changes. Here is one ordinary decision with no active route, suitable camera views and both candidates due for scoring.

```mermaid
sequenceDiagram
    participant P as RPTSearchPolicy
    participant F as FrontierSearch
    participant V as VisualReasoner
    participant S as RPT* solver
    Note over P,F: Observe the map before choosing motion
    P->>F: refresh(obs, world, on_floor=True)
    F->>F: accessible_frontiers finds edge clusters
    F->>F: observe matches clusters to nodes 7 and 12
    Note over P,F: Exploration owns this step
    P->>F: plan(obs, world)
    F->>F: _continue_leg finds no active destination
    loop Each candidate due for scoring
        F->>F: Select recorded views and mark the frontier
        F->>V: _ask sends chair query and marked images
        V-->>F: Probability for this frontier
    end
    F->>S: _order uses scores and travel costs
    S-->>F: Visit 7 before 12
    F->>P: _drive requests _navigate to node 7
    P-->>F: Route command
    F->>F: Remember node 7 as target
    F-->>P: Return command for this step
    Note over P,F: Next frame, if the leg is still valid
    P->>F: refresh, then plan
    F->>F: _continue_leg continues toward 7
    F-->>P: Next command without a new tour
```

### How the implementation stores this decision

| State | Example after choosing 7 | Why it exists |
|---|---|---|
| `nodes` | IDs 7 and 12, each with a map position | Where can the robot explore? |
| `scores` | 7 → 0.60, 12 → 0.80 | How promising does each view look for a chair? These are independent estimates, not a distribution. |
| `order` / `order_bids` | Visit 7 before 12, plus the scores used for the tour | A nearby 7 can be worth checking first even if 12 scores higher. The order is illustrative, not a fixed rule. |
| `target` / `current` | Node 7 / ID 7 | Which destination is the robot pursuing now? The policy stores the actual path in `route_memory`. |

The arrows back to the policy are intentional. [`plan()`](../sparx_agency/core/planning/object_search/frontier_search/search.py#L314) chooses **where** to go. [`_drive()`](../sparx_agency/core/planning/object_search/frontier_search/search.py#L341) asks the policy’s `_navigate()` **how** to get there. Returning a command does not mean the robot has arrived. On the next observation the policy refreshes the map and asks again.

### What if node 7 has no route?

**This is a normal return value, not a Python exception.** A candidate can pass the initial reachability check but fail the exact route request. For example, the destination may not satisfy the planner’s clearance check.

1. `_navigate()` returns `None`, so `_drive()` has no command for 7.
2. `plan()` has already removed 7 from its local `remaining` candidates. It clears the old tour and asks for an order over the remaining scored nodes, here just 12. This happens **within the same call**, not after another simulator step.
3. If 12 works, the policy gets a command toward 12. Otherwise `plan()` returns `None` and `RPTSearchPolicy._explore()` tries geometric fallback. This retry does not permanently mark 7 explored.

An actual exception follows a different path. If the VLM client raises `OSError`, [`_ask()`](../sparx_agency/core/planning/object_search/frontier_search/search.py#L181) records a service failure and returns `False` instead of inventing a probability. `ObjNavInternalError` is re-raised.

**[Unit tests](../tests/test_zson_frontier_search.py)** isolate `plan()` and `release()`: continuing a leg skips scoring and ordering, an unreachable first choice triggers a smaller solve without unscored nodes, and release preserves another frontier’s route or a target approach.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_zson_frontier_search.py
```

## AnchoredRegistry — frontier identity across observations

### Role and responsibilities

[`AnchoredRegistry`](../sparx_agency/core/planning/exploration/frontier/registry.py#L55) decides whether a newly observed boundary belongs to an existing frontier or needs a new ID. **A cluster describes one observation; a track remembers a frontier across observations.** Stable IDs let `FrontierSearch` associate earlier visual evidence with a boundary even as its shape changes.

[`FrontierSearch.observe()`](../sparx_agency/core/planning/object_search/frontier_search/search.py#L116) supplies the occupancy grid, extracted clusters, floor ID, step, agent position and arrival tolerance. The registry returns current nodes and exposes retirement events separately. It does not extract clusters, score images or choose a route. Legacy mode uses a separate position-only registry.

### State and selected methods

| Member | Responsibility |
|---|---|
| `floors` | Keep tracks and retired boundary edges separate for each floor. Identical coordinates on two floors do not imply the same frontier. |
| `by_id` / `next_id` | Look up a track, including its original node (`birth`), or allocate a fresh ID. |
| `update()` | Check existing tracks for retirement, match incoming clusters and return the nodes available now. |
| `_reached()` | Require both proximity to the original anchor and a clear line across free cells. A nearby point behind a wall does not count. |
| `_retire()` / `retirements` | Record the step and reason, suppress residual edges and report the event for this update only. The track remains in `by_id`. |

### How matching works

1. **Remember the first observation.** A new track stores its original node (`birth`), a fixed anchor, and the edges where free cells touched unknown cells. Each edge includes a direction: unknown space to the left is different from unknown space to the right.
2. **Match on the current floor.** Prefer overlap with the original edges. If the boundary has advanced slightly, also consider edges in the narrow strip beyond the original boundary. A distance limit applies to both. Proximity alone is not enough, so two nearby openings need not share an ID.
3. **Retire on evidence.** The agent can reach the anchor (`reached`), or map evidence can show that the opening was explored (`discovered`) or closed off (`sealed`). A missing cluster alone proves none of these. Retired edges are filtered before merging so a leftover fragment cannot immediately become a new destination.

### Hallway example: is this still F7?

Return to the [two-doorway hallway](#walkthrough-looking-for-a-chair-through-two-doorways). The robot is approaching Room A. The cluster at its entrance briefly disappears from extraction, but the map still shows unknown space beyond the original edge.

| Observation | Current nodes for Room A | Registry decision |
|---|---|---|
| First view of the opening | F7 | Create track 7 and save its anchor. |
| No cluster, unchanged map | None | Keep track 7 live. Absence is not evidence of discovery. |
| A slightly shifted boundary overlaps the original strip within the distance limit | F7 | Reuse ID 7 and its original anchor rather than creating another destination. |
| Robot reaches the anchor across clear floor | None | Retire F7 and report `reached` once. |

```mermaid
sequenceDiagram
    participant F as FrontierSearch
    participant R as AnchoredRegistry
    participant L as ScoreLedger
    F->>R: update with Room A edge
    R-->>F: New node F7
    F->>R: No cluster, map unchanged
    R-->>F: No current node, no retirement
    F->>R: Matching edge returns on same floor
    R-->>F: F7 again, original anchor
    F->>R: Robot reaches anchor across clear floor
    R-->>F: No F7 in current nodes
    F->>F: Read registry.retirements
    F->>L: Retire evidence for F7, reason reached
```

The second and fourth observations both return **no current node**, but only the fourth retires F7. That event tells `FrontierSearch` to retire F7 in `ScoreLedger` and remove its active score.

**[Unit tests](../tests/test_zson_anchored_registry.py)** use a synthetic doorway to check temporary disappearance, returning to a previous floor, and one-time retirement even when the same edge remains visible.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_zson_anchored_registry.py
```

## ScoreLedger — frontier scoring history and eligibility

### Role and responsibilities

[`ScoreLedger`](../sparx_agency/core/planning/object_search/frontier_search/score_ledger.py) tracks which frontiers need an initial score and which may be scored again. It lets `FrontierSearch` reuse previous evidence instead of querying the VLM on every frame.

The registry supplies stable frontier IDs. For each ID, the ledger keeps a `NodeScore` with observation and visit times, selected frame names, scoring history and lifecycle state. A frontier can be absent from the latest observation without losing its record.

The ledger **does not select images, call the VLM or plan a route**. `FrontierSearch` supplies candidate views. [`_ask()`](../sparx_agency/core/planning/object_search/frontier_search/search.py#L181) sends the request, records successful evidence in the ledger and stores the latest probability in `FrontierSearch.scores` for routing.

### Selected methods

| Method | Responsibility |
|---|---|
| `observe(step, node_ids)` | Update the set of present IDs and their timestamps. Mark a visited, unresolved node `BLOCKED` if it is observed at or after the settling deadline. |
| `pending()` | Return present, unscored `PENDING` IDs that meet the minimum age. |
| `due(views)` | Filter pending IDs to those with a usable view. **Due** is a query result, not a stored state. |
| `mark_scored()` | Record the submitted frames and evidence, set `SCORED` and preserve the first scoring time across upgrades. |
| `upgradable()` / `improved()` | Identify eligible scored nodes, then check whether proposed views meet the configured upgrade rule. |
| `mark_visited()` | Record the first visit. Repeated visits do not restart the settling interval. |
| `retire()` | Set `RETIRED`, record the reason and step, and retain the history. The reason `reached` also records a visit. |

### When is another score allowed?

| [Mode](../sparx_agency/core/planning/object_search/frontier_search/settings.py) | Rule |
|---|---|
| `anchor` (default) | Score each ID once. A new camera frame alone is not a reason to ask again. |
| `upgrade` | For an unvisited node with weak visual evidence, require enough gain in view quality or visibility through the opening without making the other measure worse. Attempt and score limits apply. |
| `three_view` | Append distinct frames to the previous selection in order, up to the configured cap (default three). |

**Low probability is not poor image quality.** A clear view with a 1% chair probability can be good evidence. A poor view with a 99% probability can qualify for an upgrade.

### Hallway example: waiting for a usable view

Return to the hallway in `anchor` mode. The robot maps F7 at the entrance to Room A before the camera can see through the doorway. At step 1, `pending()` includes F7 but `due()` does not. At step 3 the robot has a usable view, so `due()` returns F7 and `FrontierSearch` asks the VLM about the chair.

```mermaid
sequenceDiagram
    participant F as FrontierSearch
    participant L as ScoreLedger
    participant Q as VisualReasoner
    F->>L: observe step 1, F7
    F->>L: due with unusable view
    L-->>F: No request yet
    F->>L: observe step 3, F7
    F->>L: due with usable view
    L-->>F: F7
    F->>Q: Chair query and marked image
    Q-->>F: 0.60
    F->>L: mark_scored for F7 with frame and evidence
    F->>L: observe step 5, F7 again
    F->>L: pending()
    L-->>F: No pending nodes
    F->>L: retire F7 when registry reports reached
```

F7 waited two steps for its first score. At step 5, `FrontierSearch` can reuse 0.60 without another VLM call. When the registry reports that the robot reached F7, the ledger retains its history for diagnostics while `FrontierSearch` removes it from active scores.

The [unit tests](../tests/test_zson_score_ledger.py) check score reuse after absence, retirement, evidence quality versus probability, and cumulative frame selection.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_zson_score_ledger.py
```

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

## Component I/O and regression review

Use [`mp3d.component_run`](../sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/component_run.py) instead of `mp3d.run` for a **single-process, anchored RPT** diagnostic run with the same runtime environment, services, episode and policy arguments. It enables action tracing, frontier geometry and recording. Use a fresh output directory. This launcher temporarily installs instrumentation in its own process; do not run other agents in that interpreter. Standard benchmark launches are unchanged.

Each `recordings/<key>/components.jsonl` line represents one decision. `components` groups **observed boundary snapshots** by name, with `input` and `output` fields. A retained route or score is not proof of a new invocation. `calls` contains the actual monitored calls, including grid fingerprints, clusters, selected windows, VLM image hashes, solver cost matrices and orders, planner requests and tracking commands. Large arrays are identified by shape, type and digest. The log contains prompts and responses; review before sharing. Ground-truth distance is evaluator-only, not a policy input.

The footer in `latest.jpg` and `video.mp4` summarizes map changes, frontier scores, visit order, detections, masks, verification frame and score, range, PointNav activity and emitted action. `issues` flags inconsistent steps, invalid probabilities, duplicate IDs, verification timing, service failures and STOP inconsistencies. No flags does not prove semantic correctness.

### Comparing two runs

From the repository root, give the comparator two `components.jsonl` files and a new destination. For archived runs, it also accepts single-episode ZSON output directories, or an original ASCENT observer directory on the left (`identity.json`, `decisions.jsonl`, `outcomes.jsonl`, `http.jsonl`).

```bash
runtime=sparx_agency.tasks.planning.objnav_benchmark_runtime
python -m "$runtime.component_compare" "$LEFT" "$RIGHT" "$NEW_OUTPUT"
python -m "$runtime.component_review" "$PAIRED_BATCH" --video --follow
```

The first command writes `left.jsonl`, `right.jsonl` and `diff.json`. For ZSON pairs, inspect the first different **input** before blaming a component for a different **output**. For original ASCENT, only shared actions and available BLIP scores are compared. After the first different action, the agents may see different scenes. Identical prior actions do not prove identical sensor inputs.

The second command reads the paired runner’s `sample.json`, `comparison.json`, source videos and episode journals. Open `component_io/index.html` for synchronized videos and per-pair logs. Backfilled snapshots cannot recover unrecorded calls. A `DIFF` label means the recorded component evidence differs, not necessarily the action. The final banner repeats the last decision; no extra action is logged.

## When control changes

**Seeing a promising frontier is not the same as finding the target.** The VLM may favor a doorway when searching for a chair. RPT* can still choose a closer doorway first if the trip costs less. The tracker then executes only the next motion, not the entire proposed tour.

If the target controller takes over, ZSON releases the active frontier. It can still update frontier observations without issuing exploration actions. If verification rejects the chair, search can resume on that same decision using the existing map and score history. The policy reports the action actually sent to Habitat back to both the target controller and the motion tracker.






