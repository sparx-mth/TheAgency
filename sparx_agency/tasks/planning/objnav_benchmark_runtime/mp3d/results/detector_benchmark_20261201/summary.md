# Overnight Detector Benchmark Summary (2026-12-01 22:40)

Agent: `falcon-yolo` (goal-free FALCON exploration + detector + closing; zero Ollama VRAM).

## Detector Arms

| Arm | Episodes | SR | SPL | SoftSPL | Mean DTG (m) | Wrong STOPs | Timeouts | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| hm3d_closed_open_gdino | 0 | n/a | n/a | n/a | n/a | n/a | n/a | failed_eval |
| hm3d_grounding_dino | 0 | n/a | n/a | n/a | n/a | n/a | n/a | failed_eval |
| hm3d_llmdet | 0 | n/a | n/a | n/a | n/a | n/a | n/a | failed_eval |
| hm3d_yolo_world | 0 | n/a | n/a | n/a | n/a | n/a | n/a | failed_eval |
| mp3d_closed_open_gdino | 62 | 9.7% | 3.6% | 11.9% | 7.24 | 24 | 32 | stopped_early_loss (62ep) |
| mp3d_grounding_dino | 98 | 15.3% | 5.6% | 11.8% | 6.28 | 41 | 42 | stopped_early |
| mp3d_llmdet | 70 | 14.3% | 5.1% | 12.4% | 6.62 | 30 | 30 | stopped_early_loss (70ep) |
| mp3d_yolo_world | 180 | 25.6% | 8.2% | 14.8% | 4.79 | 89 | 45 | done |

## Per-Category Breakdown

### mp3d_closed_open_gdino (62 episodes)

| Category | Episodes | SR | SPL |
|---|---:|---:|---:|
| bed | 2 | 0.0% | 0.0% |
| cabinet | 9 | 0.0% | 0.0% |
| chair | 8 | 25.0% | 9.1% |
| chest_of_drawers | 1 | 0.0% | 0.0% |
| clothes | 1 | 100.0% | 48.7% |
| counter | 4 | 0.0% | 0.0% |
| cushion | 8 | 0.0% | 0.0% |
| picture | 3 | 0.0% | 0.0% |
| plant | 6 | 33.3% | 10.8% |
| seating | 1 | 0.0% | 0.0% |
| shower | 2 | 0.0% | 0.0% |
| sofa | 2 | 50.0% | 18.9% |
| stool | 3 | 0.0% | 0.0% |
| table | 6 | 0.0% | 0.0% |
| toilet | 1 | 0.0% | 0.0% |
| towel | 5 | 0.0% | 0.0% |

### mp3d_grounding_dino (98 episodes)

| Category | Episodes | SR | SPL |
|---|---:|---:|---:|
| bed | 4 | 0.0% | 0.0% |
| cabinet | 10 | 0.0% | 0.0% |
| chair | 23 | 47.8% | 17.4% |
| chest_of_drawers | 6 | 16.7% | 8.4% |
| clothes | 1 | 0.0% | 0.0% |
| counter | 4 | 0.0% | 0.0% |
| cushion | 9 | 0.0% | 0.0% |
| gym_equipment | 1 | 0.0% | 0.0% |
| picture | 6 | 0.0% | 0.0% |
| plant | 6 | 16.7% | 5.7% |
| seating | 1 | 0.0% | 0.0% |
| shower | 2 | 0.0% | 0.0% |
| sink | 1 | 0.0% | 0.0% |
| sofa | 2 | 0.0% | 0.0% |
| stool | 3 | 0.0% | 0.0% |
| table | 13 | 15.4% | 5.0% |
| toilet | 1 | 0.0% | 0.0% |
| towel | 5 | 0.0% | 0.0% |

### mp3d_llmdet (70 episodes)

| Category | Episodes | SR | SPL |
|---|---:|---:|---:|
| bed | 3 | 0.0% | 0.0% |
| cabinet | 9 | 0.0% | 0.0% |
| chair | 8 | 25.0% | 9.0% |
| chest_of_drawers | 3 | 0.0% | 0.0% |
| clothes | 1 | 0.0% | 0.0% |
| counter | 4 | 0.0% | 0.0% |
| cushion | 9 | 11.1% | 3.8% |
| gym_equipment | 1 | 0.0% | 0.0% |
| picture | 4 | 0.0% | 0.0% |
| plant | 6 | 50.0% | 18.0% |
| seating | 1 | 0.0% | 0.0% |
| shower | 2 | 0.0% | 0.0% |
| sofa | 2 | 50.0% | 23.0% |
| stool | 3 | 33.3% | 11.3% |
| table | 8 | 0.0% | 0.0% |
| toilet | 1 | 0.0% | 0.0% |
| towel | 5 | 40.0% | 12.4% |

### mp3d_yolo_world (180 episodes)

| Category | Episodes | SR | SPL |
|---|---:|---:|---:|
| bed | 6 | 16.7% | 6.8% |
| cabinet | 14 | 7.1% | 1.5% |
| chair | 25 | 44.0% | 16.6% |
| chest_of_drawers | 8 | 12.5% | 7.2% |
| clothes | 1 | 0.0% | 0.0% |
| counter | 4 | 0.0% | 0.0% |
| cushion | 20 | 40.0% | 16.9% |
| fireplace | 3 | 0.0% | 0.0% |
| gym_equipment | 1 | 0.0% | 0.0% |
| picture | 21 | 4.8% | 1.5% |
| plant | 7 | 42.9% | 14.9% |
| seating | 11 | 45.5% | 6.0% |
| shower | 5 | 0.0% | 0.0% |
| sink | 2 | 0.0% | 0.0% |
| sofa | 5 | 0.0% | 0.0% |
| stool | 3 | 66.7% | 14.0% |
| table | 37 | 32.4% | 8.6% |
| toilet | 1 | 0.0% | 0.0% |
| towel | 6 | 16.7% | 6.0% |

## Published Detector-Gap Reference (ASCENT Table VI, Full Val)

- **MP3D v1 val**: VLFM (G-DINO+YOLOv7) 36.4/17.5 | VLFM (G-DINO+D-FINE) 37.5/17.8 | ASCENT (G-DINO+D-FINE) 44.5/15.5 | ASCENT Ideal GT 58.6/30.3
- **HM3D v1 val**: VLFM (G-DINO+YOLOv7) 52.5/30.4 | VLFM (G-DINO+D-FINE) 54.1/33.0 | ASCENT (G-DINO+D-FINE) 65.4/33.5 | ASCENT Ideal GT 70.3/41.0

See `phase1_triage.md` for full category-level triage from prior runs.
