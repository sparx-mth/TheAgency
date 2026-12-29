# ZSON branch change log

Branch: `chore/zson-observed-map` · Parent: `analysis/ascent-vs-zson`

Update this file with each change on this branch. Record the reason, affected components, compatibility and tests. Replace pending labels with commit IDs when available.

## 2026-12-28

### `c3fef4d3` — paired diagnostic

Both actors succeeded independently on chair 8194nk5LbLH/000113. Forced runs matched all 34 and 46 sensor steps respectively; proposals first differed at step 13. Forced runs are not scored.

### `12ed8caa` — strict frontier VLM replay

Added `ReplayClient`, its manifest factory and a separate MP3D diagnostic launcher. No live inference on cache misses. Seven new tests within 119 passing regressions. Strict replay of pairs 1, 9 and 13 matched 104 requests across 797 steps.

### `7502771a` — component-level parity evidence

Added opt-in MP3D call tracing, JSONL, video panels and ASCENT comparison. All 20 live pairs completed at `67b856f4`; pair 15 remains unresolved. See [usage](ZSON_SOFTWARE_DESIGN.md#component-io-and-regression-review) and [tests](../tests/test_zson_component_trace.py).

### `359759ed` — Frontier package separation

Verified a clean tracked baseline at `9b5d7749`. Moved extraction, clusters, node settings and per-floor tracking into `exploration/frontier`. Moved search and scoring lifecycle into `object_search/frontier_search`; retained image selection and prompting in `frontier_views`. Legacy public imports remain available. [Four new tests](../tests/test_zson_frontier_packages.py) cover import isolation, extraction through tracking, unreachable representatives and compatibility. **367 passed, 2 skipped** (Open3D and external replay data unavailable).

### `a0101921` — Independent inference package

Verified the clean tracked baseline at `512f4654`. Moved model configuration, prompting contracts, replay, locking and identity checks into `core/inference`. A factory selects Ollama or OpenAI-compatible strategies over shared HTTP transport. Navigation-specific probes stay in the runtime. Legacy topology and planning import paths remain available. [Nine new offline cases](../tests/test_zson_inference.py) passed within **443 selected tests**. No live model or simulator run.

### Model-independent frontier scoring

Updated the design guides and diagrams to use `VisualReasoner`. Extracted `create_vlm()` for configured model and protocol selection with an optional `VLM_MODEL_DIGEST` check. Server provisioning remains external. **55 tests passed**, including five simulated factory cases. Historical evaluation records were not rewritten.

### ScoreLedger — scoring eligibility

Reorganized the design section to explain responsibilities, selected methods and scoring modes before the F7 walkthrough.

Added the NodeScore relationship, F7 sequence and scoring modes. [Three tests](../tests/test_zson_score_ledger.py) cover reuse and retirement, evidence quality versus probability, and cumulative frame selection. **65 passed** including existing ZSON, ledger, topology and live search tests. No runtime changes.

### AnchoredRegistry — frontier identity

Documented the registry contract, state and methods before the hallway example. The F7 walkthrough now contrasts temporary absence with retirement.

Extended the class diagram and traced F7 through disappearance, matching and retirement. Added [three synthetic doorway tests](../tests/test_zson_anchored_registry.py) covering identity, floor isolation and retirement. **30 passed** including ZSON and anchor topology tests. No runtime changes.

### FrontierSearch walkthrough

Embedded a hallway sketch showing the robot and the two candidate frontiers, F7 and F12.

Replaced the retry-only diagram with a normal two-doorway search across two frames. Explained saved state, route refusal versus service exceptions, and fallback. Documentation only.

### FrontierSearch — lifecycle and route ownership

Expanded the class diagram and added a retry sequence to the [design](ZSON_SOFTWARE_DESIGN.md). Added [five cases](../tests/test_zson_frontier_search.py) covering active-leg priority, reduced candidate ordering and route ownership. **26 passed** including ZSON and policy smoke tests. No runtime changes.

### Policy sequence diagram

Added a [single-step sequence diagram](ZSON_SOFTWARE_DESIGN.md#policy-sequence--one-navigation-step) showing frontier exploration versus target closing, action filtering and blocked movement feedback. Documentation only.

### `6298073e` — Policy responsibilities and tests

Expanded the class diagram and separated shared episode management from RPT frontier decisions in the [design](ZSON_SOFTWARE_DESIGN.md#policy-package). Added [four tests](../tests/test_zson_policy.py) for command caching, action ordering, closing takeover and fallback priority. **21 passed** including existing ZSON and policy smoke tests. No runtime changes.

### `843d85d9` — Policy package

Split `policy.py` into `policy/observed_search_policy.py` and `policy/rpt_search_policy.py` to isolate shared behavior from frontier search. Kept policy and settings imports through `__init__.py`, including lazy legacy access. Updated design links and boundary tests. Both class ASTs matched the original. **66 passed, 1 failed**: the computed-import scan also failed on the unchanged parent revision.

### `77e0556f` — Architecture and occupancy mapping

- Added the existing runtime and class diagrams to version control in [ZSON software design](ZSON_SOFTWARE_DESIGN.md). Documented how `ObservedMap` translates depth and pose into free, occupied and unknown cells.
- Added a [synthetic wall test](../tests/test_zson_observed_map.py) to verify that the map retains evidence after a 180° turn. **1 passed.**

### `e43a5a6c` — Collision feedback

- Documented the `notify_blocked()` call chain, scrape and transition exceptions, and barrier expiry. No collision logic changed.
- Added a second map test: clear rays erase a single contact, but repeated contact protects adjacent cells while the agent’s center remains free. **2 map tests passed.**

### `87b244d1` — Map inspection and diagnostics API

- Added a lightweight `ObservedMap.__repr__()` showing floor count, active floor, resolution and sticky bump count without hashing grids.
- Renamed `ObservedMap.integrity()` to `diagnostics()`. External Python callers must update the method name. The recorded `floor_maps` key and per-floor payload are unchanged.
- Updated all three policy callers and the blocked-evidence and spawn-floor-guard tests. The blocked-evidence test now reads both counters from one snapshot. **51 tests passed** across those suites and the map tests.

### `87b244d1` — Shared episode reporting

- Added [DiagnosticsProvider and collect_diagnostics](../sparx_agency/core/planning/object_search/diagnostics.py). Named providers need no inheritance. Missing optional providers retain their keys with `None`; exceptions propagate.
- Migrated `episode_info()` in `RPTSearchPolicy` (12 providers), `LegacyRoomSearchPolicy` (22) and `FalconYoloBaseline` (8). Kept custom telemetry, counters and FALCON’s building report separate. JSON field order may change; navigation decisions are untouched.
- Added [collector tests](../tests/test_zson_diagnostics.py) for mixed payloads, one call per registration, optional providers and error propagation. **17 tests passed** with RPT smoke and mapping tests; **34 passed** with legacy and FALCON tests. These runs overlap.


