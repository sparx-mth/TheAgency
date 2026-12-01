# Laptop Handoff — ObjectNav Detector & VLM Workflow

Copy-paste to Copilot on the laptop:
> Read `sparx_agency/tasks/planning/objnav_benchmark_runtime/mp3d/results/detector_benchmark_20261201/LAPTOP_HANDOFF.md`, `summary.md`, and `phase1_triage.md`, then summarize overnight results and propose the highest-impact next step we can build and unit-test on this laptop.

---

## 1. Branch & Ownership

- **Branch**: `daphna/objnav-detector-workflow` (branched from Nadav's `26f19d1d`, tracks `origin/daphna/objnav-detector-workflow`).
- **Owner**: Daphna (`daphnaa`) — owns **object detection** and **VLM questioning** for zero-shot ObjectNav on HM3D and MP3D, benchmarked against **VLFM** and **ASCENT** (Nadav owns RPT* planning).
- **Sync note**: The office GPU PC may still auto-push updates to `summary.md` in this folder overnight. Always run `git pull --rebase` before pushing from the laptop, and do not edit `summary.md` on the laptop to avoid merge conflicts.
- **Constraints**:
  - English only in code, comments, docs, and replies.
  - Everything in `sparx_agency/core/` must remain **Python 3.8 + numpy 1.17 + scipy-free** (`from __future__ import annotations`, no `@dataclass(slots=True)`, no `match`/`case`, no runtime `X | Y` or builtin generics).
  - Preserve Nadav's strict `--standard-inputs` contract (`grounding_dino` only).
  - Run pytest with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 <python> -m pytest <paths> -q`.

---

## 2. Already Implemented & Verified on This Branch

1. **Closed-set COCO D-FINE + Open-Vocab Router (VLFM / ASCENT pattern)**:
   - `sparx_agency/core/mapping/detection/dfine.py` — `DFineDetector` (COCO-80, aliases all 6/6 HM3D targets and 8/21 MP3D COCO targets back to exact caller prompts; handles HuggingFace `config.model_type == "d_fine"`).
   - `sparx_agency/core/mapping/detection/closed_open.py` — `ClosedOpenDetector` + `split_prompts_closed_open` routing COCO prompts to D-FINE and non-COCO prompts to the open detector (`grounding_dino`, `llmdet`, `yolo_world`).
   - Registered as `dfine` and `closed_open` in `registry.py` and wired into `sparx_agency/tasks/mapping/scene_graph/serve/{detector_args.py,backends.py,detection_server.py}` (`--backend closed_open`, `--dfine-model`, `--dfine-conf`, `--open-backend`, checkpoint hashing, `/detect/scoped`).
2. **Context-Grounded Frontier VLM Prompt (`boxed-frontier-context-v3`)**:
   - `sparx_agency/core/planning/object_search/frontier_views/{scoring.py,settings.py,search.py}` — asks the VLM for room context + visual cues + 0–100 score; keeps `v2` backward compatible.
3. **Contrastive Room+Class VLM Target Confirmation & `STOP` Gate**:
   - `sparx_agency/core/planning/object_search/perception/vlm_confirm.py` — full red-boxed view + zoomed crop panel, forced choice over `{target, top confusable distractors, "other"}` + room label (defeats VLM yes-bias).
   - `sparx_agency/core/planning/object_search/closing/target_closing.py` — opt-in `TargetClosingSettings.vlm_confirm_stop` (default `False`) and `vlm_confirm_min_confidence` (`0.60`) hooked into `_terminal()`, releasing & turning away on veto and logging counters in diagnostics.
   - `sparx_agency/tasks/planning/objnav_benchmark_runtime/policy_factory.py` — allows `closed_open` (and `grounding_dino`/`llmdet`) for `--agent rpt` outside `--standard-inputs`, and validates both frontier and confirmation JSON replies when `vlm_confirm_stop=True`.
4. **SOTA Reference Tables**:
   - `sparx_agency/tasks/planning/objnav_benchmark_runtime/{hm3d,mp3d}/sota.py` — ASCENT & VLFM Table VI detector-gap reference rows.
5. **Verified Tests (before leaving office PC)**:
   - Core/detection/frontier/object_search/serve/SOTA/Python-3.8 contract: `501 passed` + `127 passed`.

---

## 3. What Ran Overnight on the Office GPU PC

Check **`summary.md`** in this directory for live/completed metrics and per-category SR/SPL, plus **`arms/<arm>_episodes.csv`** and **`arms/<arm>_summary.json`** for episode-by-episode comparisons across detectors (wrong-STOP distance, steps, scene, and category regressions). Note: overnight runs use `--lean`, so raw episode RGB frames are not saved.
- `mp3d_yolo_world` (completed): **25.6% SR / 8.2% SPL / 4.79 m DTG** (`180` eps). Main bottleneck was **89/180 (49.4%) wrong STOPs** (`78` stopped > 2.0 m from any goal — pure false positives, worst on `picture`, `table`, `chair`, `cabinet`, `cushion`), vs `45` timeouts.
- `mp3d_grounding_dino` (stopped early at `98/180` eps): **15.3% SR / 5.6% SPL** vs `yolo_world` **23.5% SR / 9.0% SPL** on the exact same 98 episodes — still ~41% wrong STOPs plus ~44% timeouts from packing 57 MP3D labels into GroundingDINO's single text prompt.
- Running / queued overnight (`falcon-yolo` baseline, seed 17, MP3D 180-ep single-storey + HM3D 120-ep):
  1. `mp3d_closed_open_gdino` (`D-FINE-large` `--dfine-conf 0.25` + `GroundingDINO` `--conf 0.05`) — started live after stopping `mp3d_grounding_dino`.
  2. `mp3d_llmdet`
  3. `hm3d_closed_open_gdino` (and `hm3d_*` arms if budget permits)
- **Two-sided early-stop watchdog (`early_stop_watchdog.py`)**: Arms with status `stopped_early_win` or `stopped_early_loss` were stopped intentionally once statistically clear so remaining GPU budget goes to later arms (all completed episodes are preserved in `arms/*_episodes.csv`):
  - `stopped_early_loss`: `>= 60` eps with `SR < 10%` or trailing `yolo_world` by `>= 7 pp` (`>= 5 pp` at `>= 90` eps) with `SPL <= baseline`.
  - `stopped_early_win`: `>= 90` matched eps ahead of `yolo_world` by `>= 8 pp` SR and `>= 2 pp` SPL (or `>= 80` eps with `SR >= 55%` when no dataset baseline exists yet).
- **Multi-agent GPU coordination on the office PC**: Coordinated with Claude via `/tmp/gpu0.lock` (`flock`) and `/tmp/gpu_plan_{copilot,claude}.md` (ports `18192–18195` reserved for Copilot). Claude already ran offline frame benchmarks (`~/verify_diag/detcmp/RESULTS.txt`, `phrasing/RESULTS.txt`, `PERSIST_RESULTS.txt` on the office PC) — do not duplicate those frame-only tests.

---

## 4. Recommended Laptop Tasks (No GPU Required)

1. **Analyze `summary.md`**:
   - Compare `mp3d_closed_open_gdino` vs `mp3d_yolo_world` vs `mp3d_grounding_dino` vs `mp3d_llmdet` on:
     - Overall SR, SPL, Wrong STOPs, Timeouts.
     - **COCO targets** (`chair`, `table`, `sofa`, `bed`, `toilet`, `plant`, `sink`, `tv_monitor`) vs **non-COCO targets** (`picture`, `cabinet`, `cushion`, `chest_of_drawers`, `counter`, `stool`, `towel`, `fireplace`, etc.).
2. **Design & Unit-Test Next Fixes Based on Remaining Bottlenecks**:
   - If **wrong STOPs remain high on non-COCO categories** (`picture`, `cabinet`, `cushion`):
     - Build a ready-to-run `--policy-config` JSON preset enabling `vlm_confirm_stop: true` + `frontier_prompt_version: "boxed-frontier-context-v3"` for `--agent rpt --detector-backend closed_open`.
     - Consider whether `vlm_confirm` should also gate *early commitment* (avoid wasting 50–100 steps approaching an obvious wall/door hallucination) or stay strictly at `_terminal()` STOP to minimize VLM latency.
     - Add category-aware 3D geometry sanity filters (e.g., min/max height & bbox extent priors) or stronger multi-frame persistence for noisy open-vocab categories.
   - If **COCO recall or D-FINE threshold is too conservative/permissive**:
     - Review `--dfine-conf` (ran at `0.25`) vs `TargetClosing` `detection_confidence` (`0.30`).
   - If **timeouts dominate** on `grounding_dino` / `closed_open`:
     - Review open-vocab prompt phrasing (`mp3d` synonyms in `core/planning/objnav/labels/datasets/mp3d.py`) and `boxed-frontier-context-v3` frontier guidance.
3. **Keep All Changes Pure & Tested**:
   - Write targeted pytest cases for every new rule/filter and run the Python 3.8 contract test before pushing back to `origin/daphna/objnav-detector-workflow`.
