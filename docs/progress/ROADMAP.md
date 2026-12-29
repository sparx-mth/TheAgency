# Roadmap

High-level direction only — no implementation detail here. Each line becomes a progress
entry under `entries/` when work actually starts on it.

## Now
- [x] Beat CSV ASCENT on both paired SR and SPL → [entry 066](entries/066-ascent150-loop.md)
- [ ] Attribute MP3D ASCENT recoveries and regressions on 150 fixed starts → [entry 064](entries/064-mp3d-target150.md)
- [ ] Compare five MP3D failures to full upstream ASCENT at matching decisions → [entry 065](entries/065-mp3d-ascent-csv5.md)
- [ ] Improve MP3D ASCENT ObjectNav success **and** SPL under the official protocol → [entry 063](entries/063-mp3d-ascent-conversion.md)
- [ ] MP3D household ObjectNav: recover visible boxes and close on the verified instance; measure paired gains **and losses** → [entry 058](entries/058-mp3d-ascent-instance-closing.md)
- [ ] Full stable ZSON validation, four fresh VLM arms on MP3D followed by four on HM3D → [entry 054](entries/054-zson-weekend-validation.md)
- [ ] Four-model, two-policy MP3D hard-400 campaign and target-switching audit → `entries/052-mp3d-hard400.md`
- [ ] Native grounded-only Gibson evaluation: three buildings, three episodes each, all videos and failures retained → `entries/009-grounded-vlm-gibson-evaluation.md`
- [ ] ObjectNav exploration efficiency: no redundant spinning, no route-interrupting camera inspections, frontiers ranked by worth → `entries/010-objnav-exploration-efficiency.md`
- [ ] ObjectNav room-search loop: bounded in-room exploration, then re-classify → re-estimate → re-order → transit to the next room's nearest frontier → `entries/011-objnav-room-search-loop.md`
- [ ] ObjectNav robustness: a failed plan or model keeps the agent exploring (nearest frontier, never a spin), stairs from the simulator's ground truth with an explicit up/down decision, YOLO-only detector default → `entries/012-objnav-fallback-gt-stairs-yolo-default.md`
- [ ] The published Gibson ObjectNav validation benchmark (1,000 episodes, 5 scenes, SR/SPL/DTG) run to completion, detached and monitored → `entries/026-full-gibson-val-run-detached-monitor.md`
- [ ] ObjectNav target closing: an image-space pitch servo (the box in the frame drives LOOK_DOWN/LOOK_UP), a whole-box confident STOP, and the toilet fixes verified against couch/tv/bed → `entries/027-bbox-pitch-servo-and-closing-regression-check.md`
- [ ] The published Gibson val benchmark re-run with the toilet closing fixes, SAM off (A) then SAM on (B), and the two compared against each other and the 2026-10-08 baseline → `entries/028-gibson-val-rerun-closing-fixes-sam-off.md`
- [ ] The published Gibson val benchmark on the 8 GB laptop: `qwen2.5:3b-instruct` in both LLM roles, box depth (SAM off), lean records, resumable across a reboot, with the per-episode data a failure analysis needs → `entries/029-gibson-val-3b-laptop-run.md`
- [ ] ObjectNav on HM3D v1/v2: one shared navigation core (RPT*, room-search loop, fallback, YOLO default) behind two task modules, GibsonTask and HM3DTask → `entries/013-objnav-shared-core-hm3d-task.md`
- [ ] The published Gibson val benchmark re-run on the search and closing fixes of 2026-10-13/14 (frontier exploration, the LOOK pair, the STOP overshoot), compared per scene and per category against the 2026-10-12 run → `entries/030-gibson-val-rerun-search-closing-fixes.md`
- [ ] The Gibson-validated method on HM3D v1/v2 unchanged (`core/planning/object_search/` merged into the HM3D branch; only the adapter is HM3D), with one launcher per benchmark on one shared service library; three recorded episodes, the smoke cover and the published v2 val split are blocked on the licensed scenes on this laptop → `entries/033-hm3d-under-the-gibson-method.md`
- [x] ObjectNav exploration ablation (SR 0.665 / SPL 0.337 / DTG 1.75 m vs 0.792 / 0.464 / 0.94 m): goal-free planar FALCON + the same YOLO perception + the same closing, no LLM/RPT*/rooms, fifteen recorded episodes for review and then the 1,000-episode Gibson val split beside the full method's SR/SPL/DTG → `entries/032-falcon-yolo-exploration-baseline.md`
- [x] ObjectNav target closing for a television: the box's range read around a surface standing in front of the object, and a standoff ring that widens to reach a big object instead of releasing a correct lock → `entries/031-tv-closing-occluder-range-and-widened-standoff.md`
- [x] The published Gibson val benchmark with Segment Anything on (the B arm) and the 3B/14B LLM pair, compared against the SAM-off runs → `entries/034-gibson-val-14b-sam-on.md`
- [ ] ObjectNav decision hierarchy: exits (GAPs) are a room's attributes to the oracle and the room's own visit walks them -- no standalone gap nodes or probabilities in RPT*; a finished room with GAPs left is reopened for them; to be flown on a toilet episode → `entries/035-objnav-room-level-gaps.md`
- [x] ObjectNav: a target set is a target reached -- the committed transit survives the partition renumbering its room, the scene graph is not rebuilt while the route is walked, repeatedly unreachable places are given up, frontiers split per side of an unknown block; recordings reviewed by step from the log (map journal + `review_recording.py`); 25/25 flown, SR 0.880 / SPL 0.631, 4x faster → `entries/036-objnav-committed-target-and-log-review.md`
- [x] The published Gibson val benchmark on entry 036's code with `qwen2.5:3b-instruct` in both LLM roles, on the 8 GB laptop with every process held to 60 % of the CPU, RAM and VRAM (YOLO-World on the CPU), compared against entry 030's 3B run; SR 0.750 / SPL 0.458 / DTG 1.48 m against 0.792 / 0.464 / 0.94 -- SR down beyond noise, toilet searches end at the action limit → `entries/037-gibson-val-3b-laptop-capped.md`
- [x] ObjectNav on HM3D, robust rather than tuned: the fifteen replayed failures read action by action -- a crash after an accidental descent, squeezes a non-sliding body cannot walk, a self-made cage of bump marks, an escape probe with no candidate, a relocation rung that never yields -- each fixed with the smallest generalising change and the fifteen replayed → `entries/038-hm3d-replay15-robustness.md`
- [ ] FALCON BEV click-to-fly for Rooster/Sphera, end-to-end and reliable → `entries/001-falcon-rooster-clickfly.md`
- [ ] Move every Rooster node still running on the bare host into `robotican_dev`/`theagency:robotican` → `entries/002-rooster-full-containerize.md`
- [ ] Incoming updated FALCON/planning drop from the user — integrate and re-verify → `entries/003-falcon-planning-update.md`
- [ ] BEV click-to-fly: smooth, occupancy-aware navigation to the clicked point → `entries/004-occupancy-aware-navigation.md`
- [ ] YOLO-detected object label + position ("barrel") as a FALCON navigation goal → `entries/005-yolo-object-navigation.md`
- [ ] Calibrate/tune the FALCON->Rooster velocity controller against real drone behavior → `entries/007-rooster-velocity-controller.md`

## Next
- [ ] Track down the noisy/speckled occupancy map (vendor CDR corruption suspected, not confirmed as the full explanation)
- [ ] Resolve which battery-capacity config file Sphera actually reads (`rqs7-private-parameters` vs `rooster-private-parameters`, currently `10000.0` vs `1000.0`)
- [ ] Split today's Sphera/FALCON fixes off `create_devcontainer_daphna` onto their own `fix/` branch
- [ ] XTEND sibling Docker layer (`Dockerfile.xtend`) reusing `base_cuda`/`ros2_humble`/`perception`

## Later / ideas
- Revisit MP3D micro-frontier pruning in a new experiment only after narrowing the detector performance gap to ASCENT. [Entry 062](entries/062-ascent-pruning.md) closed without a full comparison.
- Long-tail migration of remaining DA3-consumer scripts/launch files to the model registry (explicitly deprioritized for now)
- Visual ObjectNav: compare the eight frontier partitions (baseline, four published, three local) on paired starts, the reference `opening_visit` against the baseline first (not part of [058](entries/058-zson-frontier-partitions.md) or [059](entries/059-local-frontier-partitions.md)).

## Done
- [x] Run baseline and all seven frontier clustering blocks with GT perception on the same locked 500 MP3D episodes as the detector campaign → [entry 061](entries/061-clustering-ablation-gt-500.md)
- [x] Complete the locked 500-episode MP3D benchmark for baseline and all seven frontier clustering blocks, with checkpoint recovery and a verified final comparison → [entry 060](entries/060-clustering-ablation-500.md)
- [x] Design local frontier partitions for the visual question, measure them on recorded maps and routes, and make them selectable beside the published ones → [entry 059](entries/059-local-frontier-partitions.md)
- [x] Audit HM3D/MP3D frontier assignment and port reproducible paper kernels without changing the visual baseline → [entry 058](entries/058-zson-frontier-partitions.md)
- [x] Audit PIGEON and ASCENT on MP3D; smoke both, preflight the frozen 50 starts, leave the office campaign unrun → [entry 056](entries/056-mp3d-preset-audit.md)
- [x] Add an independently selectable ASCENT detector and closing to the MP3D comparison; validate one start only → [entry 055](entries/055-mp3d-ascent-closing.md)
- [x] Full stable ZSON validation: four VLMs on MP3D and HM3D, all 16,780 episode scores verified → [entry 054](entries/054-zson-weekend-validation.md)
- [x] Soft visual frontier commitment tested on all 64 matched MP3D starts; rigid had the best 8B SR/SPL → `entries/053-soft-frontier-commitment.md`
- [x] Anchor visual ObjectNav frontiers, bound evidence upgrades, and compare five profiles on 64 paired MP3D starts → `entries/051-anchored-visual-frontiers.md`
- [x] Compare three frontier VLMs on the full MP3D GT split against the frozen Qwen2.5-VL 7B policy → `entries/050-mp3d-vlm-sequence.md`
- [x] Selectable YOLO / Grounding DINO + BLIP-2 perception for Gibson, with auditable visual verification → `entries/008-grounded-vlm-perception.md`
- [x] GPU hardware-detection consolidation, model/engine registry, x86 dev container for Sphera/ROBOTICAN (commit `55f96e33`)
- [x] Rooster/Sphera takeoff, video streaming, depth `.npy` output, closed-loop altitude hold
- [x] Rooster frame capture → direct relay to the Jetson, orchestrated via mission_control.py → `entries/006-rooster-frame-jetson-relay.md`
