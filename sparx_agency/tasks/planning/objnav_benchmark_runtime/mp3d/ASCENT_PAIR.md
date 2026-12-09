# MP3D: isolate detector recovery from closing changes

**While resources are busy use only `prepare`, `report` or `native-snapshot`.** These read local metadata/journals; they do not render, call a model, download weights or ping a service. `run` is separate and requires `--resources-free`. Never point a new treatment at an existing run directory.

From the repo root, with the frozen `runs/mp3d_ascent_loss698/cohort/` and original audit exports available:

```bash
pair=sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair
py=.venv/bin/python
study=runs/mp3d_ascent_instance_study
native=runs/mp3d_ascent_loss698/native_cbed01f9
"$py" -m "$pair" prepare "$study/reference-dev" --pre-fix --source "$native/source"
"$py" -m "$pair" prepare "$study/fixed-dev"
"$py" -m "$pair" report "$study/fixed-dev"
# Optional immutable cut of the *other*, weights-only experiment, with measured coverage:
"$py" -m "$pair" native-snapshot "$study/weights-only-snapshot"
```

`prepare` refuses an existing output and cross-checks the cohort's 698 unique ordered IDs, digest, failure ledger, all 2,195 historical outcome rows, target labels and official content-file receipts. If moving the archives, supply `--cohort`, `--history` (the audit's `paired_episodes.csv`) and `--population` (the archived `mp3d-v1-val.json`); the provenance's `old_run` must also resolve to the original manifests. An edited source must get a fresh trial. Copy a clean checkout before long runs; `--source` may point to that checkout. Do not edit the active replay's detached source.

**Dev is a controlled diagnostic slice of val, not an unbiased SR estimate.** It contains one case from each historical loss mechanism, extra picture/shower/seating cases and one prior detector win per selected loss. Controls are matched by target and scene when available; the original detector had no picture/shower/seating wins. `--selection cohort` freezes exactly the 698 (conditional recovery only). `--selection full` freezes all 2,195 official starts. Use new paths for each selection and each change. Never tune thresholds on the full cohort. The evaluator's success rule, step budget and stair policy are unchanged.

**Later, only on an available workstation** with the native detector environment, CPU MobileSAM, installed MP3D assets, and the same externally managed Qwen3-VL-8B endpoint (`LLM_BASE_URL`):

```bash
"$py" -m "$pair" run "$study/reference-dev" --resources-free
"$py" -m "$pair" run "$study/fixed-dev" --resources-free --against "$study/reference-dev"
```

Each trial executes `ascent-legacy-closing` then `ascent`, serially, using the same scoped detector, masks, VLM, 8192 context, seed 17, ordered ID JSON and log-only recording. The native **reference-dev** pair isolates closing before these fixes. **Fixed-dev** uses the corrected detector in both arms. The legacy-to-legacy difference isolates perception; `ascent_vs_legacy` isolates closing on identical perception; `ascent_vs_prior_ascent` measures the combined change against the native reference rather than the historical converted detector. Reuse an existing trial only for identical-source resume. Use `report … --against …` to refresh a report after an interruption.

**Read and share:** `original_failed_698_ids.txt` is the original baseline. `share/<arm>_failed_698_ids.txt` contains only actually scored failures in that arm and cohort. `share/outcomes.csv` has one row per selected start and arm. `share/summary.json` reports paired coverage, gained/lost ID lists and net = gained − lost, SR, mean SPL (including failures), **target** STOPs outside the official zone, total actions and mean steps. A failed target STOP is a location error, not proof of misclassification. Safety halts do not count as target STOPs. Pending and agent-error rows are explicit and excluded from paired denominators; before a run metrics are null, **not zero**. A dev failure list is not the other 686 unrun cohort members. Do not report a partial or conditional result as full validation.

Before promotion, inspect every lost success and new out-of-zone target STOP and compare labeled positive **and negative** fixed views at the unchanged gates (especially pictures near seating, cabinets or shower fixtures). Check recorded target IDs, source crops, actual last action and route counters on disagreements. Passing fake-detector tests or rescuing a stored proposal is not evidence that real precision, SR or SPL improved.

For a small real-image check before navigation, use `mp3d.ascent_box_probe` in the same module namespace as `ascent_pair`. **Later**, run `collect --resources-free --index <audit>/frames/index.json --url <dedicated-native-service> --output <new-file>` once with each detector version, serially. Run `compare BEFORE AFTER --output <new-report>` offline. All three queries are issued on each of the same pixels. A picture claim overlapping an annotated shower is a measured distractor claim; an unlabeled patch elsewhere in the room is **not** assumed negative. The report checks frame hashes, wire bytes, native components and gates, counts matched positive views and flags increases in distractor claims even when they cancel across images. It does not estimate full-frame precision or navigation gains.

