# 064 - Indoor navigation presentation

**Branch:** `feat/navigation-brief`

**Status:** done

**Roadmap item:** [Present the navigation system](../ROADMAP.md#done)

## Goal
Build a compact, editable talk with short embedded videos, presenter notes and a static copy.

## Why
The speaker should be able to select individual slides without conflating the voice demo, object-search benchmarks and depth-noise illustration.

## Steps
- [x] Trace the speech, perception, search, learned navigation and control paths; locate completed experiments and recordings.
- [x] Verify the metrics against episode records and prepare short, attributed media.
- [x] Compose the slides and notes; render a PDF and verify layout, media and playback packaging.

## Open questions
- None. The doorway comparison is illustrative, not a measured head-to-head result.

## Notes
- 2026-12-16: Base `f835f981`. Work in a separate checkout to leave the active ASCENT experiment alone. FlowNav takes an image goal without depth; the hospital language demo uses InternVLA-N1 with RGB-D.
- 2026-12-16: Checked the success counts, SPL and identities of the 16,780 full-split results and 8,000 subset results. The two campaigns have different protocols. The new mask is an offline MobileSAM pass, not part of the Gibson score. Replaying 172 decisions reproduced the MP3D final grid exactly.
- 2026-12-16: In the doorway fixture, weighted A* found a route from both test poses on the clear map and neither after two cells were marked occupied. The animation scripts a fresh observation; no distance threshold or comparative model performance was measured.

## Result
[Presentation and source guide](../../presentation/README.md) · [Changelog](../../../CHANGELOG.md#unreleased)

Five core slides plus one optional architecture slide. Checked all six rendered pages for text collisions and margins, the chart against the archived counts, and each PowerPoint video relationship and poster. Decoded all three H.264 clips (6, 10 and 8 seconds). Tested selection, notes, fullscreen and playback in offline Chrome. PowerPoint itself was not available on Linux.
