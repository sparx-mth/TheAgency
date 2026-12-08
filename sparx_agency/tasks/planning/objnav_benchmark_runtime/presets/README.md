# Policy presets

Named `--policy-config` files (JSON objects of `RPTSettings` overrides) and the services each one needs.
A launcher selects one with `--preset <name>` (`mp3d/run_benchmark.sh`); the file can also be passed to any
entrypoint's `--policy-config` by hand.

| Preset | Policy config | Detector service | Segmenter |
|---|---|---|---|
| `pigeon` | `pigeon.json`: `target_closing.method = "pigeon"`, `segmentation = true` | `--backend pigeon` (YOLOv7-E6E + OWLv2, `serve/configs/pigeon_mp3d.json`) | MobileSAM |
| `pigeon-legacy-closing` | `pigeon-legacy-closing.json`: `target_closing.method = "legacy"`, `segmentation = true` | the same | the same |

## `pigeon`

The perception, object memory, verification and STOP of PIGEON (arXiv 2511.13207, `pechpo/pigeon` at
`4640ab7`) under this repository's own exploration (frontier clustering, frontier VLM scoring, RPT*, Hybrid A*),
which the preset does not change.

- Every constant is a default of `closing/pigeon_settings.PigeonClosingSettings` (and, nested under `fusion`,
  of `core/mapping/objects/pointcloud_fusion/settings.FusionSettings`). The preset file overrides none of
  them; the run record (`run.json`, `method.adaptation.target_closing.pigeon`) states them all.
- To change one for an experiment, copy the file and add it under `target_closing.pigeon`, for example
  `{"target_closing": {"method": "pigeon", "pigeon": {"final_check": {"enabled": false}}}}`.
- It needs the `pigeon` detector backend (the pre-STOP check re-detects the target on stored frames through
  the service's `/detect/recheck`), a segmenter and the visual agent (`--agent rpt`). Each is refused loudly
  when missing.
- It needs a vision-language server whose context window holds several camera frames in one request: four
  views before a STOP, and two maps with four views when the agent stagnates. The launcher asks for
  `LLM_NUM_CTX=8192` under this preset (the frontier scorer's default is 4096, which four 640x480 frames
  overflow for `qwen2.5vl`), and the policy factory sends the largest such request once at start-up
  (`closing/pigeon_verifier.probe`): a server that cannot take it stops the run there, instead of every final
  check failing quietly later.
- It keeps every frame of an episode (RGB and depth, about 2.1 MB a step at 640x480; at most about 1.1 GB at
  the 500-step limit, released at the next reset).

## `pigeon-legacy-closing` (the ablation)

The same detector pair and masks with `closing/target_closing.TargetClosing`, the closing every other run of
this repository uses: what the PIGEON memory, verification and STOP rules add is the difference between the
two presets on the same starts. `target_closing.method` is the one switch; `"legacy"` is its default.
