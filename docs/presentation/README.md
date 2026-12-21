# SPARX Agency · indoor navigation · IAI edition

**Slide order:** 1 System map → 2 Perception → 3 ZSON → 4 Doorway → 5 Results → 6 Voice.

**Slide 5:** MP3D v1 validation, **37.31% SR** (819/2,195) and **14.61% SPL**. This is the [measured ASCENT + CogNav control](../progress/entries/063-mp3d-ascent-conversion.md), with pruning off, not a projected gain. See `runs/mp3d_conversion_063/off-audit.json` → `measured`. The chart shows both metrics on a 0–100% scale. The four-model ranges are separate ideal-perception results.

The white 16:9 content layout uses the supplied IAI ENG logo and footer, centered blue titles and gray supporting text. Arial Narrow and Arial substitute for the unavailable Almoni Tzar and Almoni fonts. The previous edition remains at commit `18357457`.

[Editable PowerPoint](SPARX-Agency.pptx) · [Static PDF](SPARX-Agency.pdf) · [Offline slide player](SPARX-Agency.html)

Open the HTML file and press **S** to choose all six, **Five core slides** (2–6), **Three-slide demo** (4–6), or any subset. **← / →** navigate, **Space** plays or pauses, **F** toggles full screen and **N** shows notes on the same display. The counter shows your selection position; the footer identifies the original slide.

In PowerPoint, reorder or hide slides as needed and click a video in Slide Show view. The three clips are silent and embedded. The PDF uses stills. The notes under each slide include talking points and sources.

## Presenter cues

Start with the two planning approaches. Play the chair clip (2), table search (3) and illustrated doorway (4). Report the detector result (5), then close with the Hebrew request and the two VLA heads (6).

## Source index · earlier 500-start studies are historical only

- **Voice.** [Offline speech and translation](../../sparx_agency/core/audio/README.md) and the [SJTU hospital replay](../../sparx_agency/tasks/planning/sjtu_internvla_n1/README.md#record-the-laptop-demo). Hebrew is an example phrasing of the recorded English instruction. The cutaway illustrates the request, not the flown track. The replay demonstrated motion, not confirmed room entry.
- **System map.** [Planners](../../sparx_agency/core/planning/planners/README.md), [smoothers](../../sparx_agency/core/planning/smoothers/README.md), [learned policies](../../sparx_agency/tasks/planning/vlas/README.md) and [platforms](../../sparx_agency/robots/README.md) are choices. In particular, BIT* is a 3D planner, not a stage of the ObjectNav benchmark.
- **Perception · 6 s.** Camera crop from `runs/benchmark_25episodes_20261022T081925Z/Markleeville/recordings/db00fb012441/video.mp4` in the primary project checkout. Gibson `Markleeville/000003`, 18 decisions, successful STOP. The thumbnail redraws the recorded chair box. The [MobileSAM](../../sparx_agency/core/mapping/segmentation/sam_prompted.py) mask was generated offline from `final.jpg` with that box, then outlined over the saved depth view. It covers 113,743 of 167,616 box pixels. The original run did not use segmentation.
- **ZSON · 10 s.** [Policy](../../sparx_agency/core/planning/object_search/README.md) and [pseudocode](../zson_vlm_pseudocode.tex). The replay uses the map journal, steps and poses in `runs/mp3d_conversion_063/sam-ultralytics-baseline/run/B6ByNegPMKs/recordings/112ba0d6a766/`. It is one selected MP3D development episode with Qwen3-VL 8B and ASCENT closing, not camera footage or a benchmark average.
- **Doorway · 8 s.** [FlowNav](../../sparx_agency/core/planning/vlas/flownav/policy.py) accepts RGB and a goal image. The visual cue is drawn, not a FlowNav prediction. The right side uses weighted A* on the [doorway fixture](../../sparx_agency/core/planning/object_search/navigation/tests/rig.py), with columns outside `[37,88)` blocked. From both (4.9, 2.1) and (4.9, 5.1) m to (7.9, 6.0) m, the clear grid yielded a route; marking cells `[58,59]` and `[61,60]` occupied prevented one. The animation assumes a closer observation clears those two errors. It does not measure sensor noise or compare success rates.
- **Results.** The [detector study](../../runs/clustering_ablation_7blocks/FINAL_COMPARISON_REPORT.md) and [ground-truth study](../../runs/clustering_ablation_7blocks_gt/FINAL_COMPARISON_REPORT.md) used the same 500 starts per variant. The separate [full validation](../progress/entries/054-zson-weekend-validation.md) used ideal perception throughout. See [episode scores](../../sparx_agency/tasks/planning/objnav_benchmark_runtime/results/zson_weekend_20261203/episodes.csv). SPL weights successful episodes by path efficiency; unsuccessful episodes contribute zero.

The local recording directories are provenance only. No external model, server, recording tree or network connection is needed to present.
