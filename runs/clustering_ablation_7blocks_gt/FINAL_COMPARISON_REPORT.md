# 7-Block Frontier Clustering Ablation — Final Comparison Report

## 1. Run Provenance & Episode Lock Audit

- **Run directory:** `/home/user1/GIT/TheAgency.worktrees/copilot-worktree-2026-12-09T07-27-04-b4b4/runs/clustering_ablation_7blocks_gt`
- **Locked manifest:** `mp3d_v1` / `val` (seed `20261210`, `500` episodes across `11` scenes and `21` categories)
- **Manifest SHA-256:** `e93e007b372fb786bcae15a2417f3779b629ac920f4974900e301fc359cbe574`
- **Complete (all 8 variants × 500 episodes):** `True`
- **Shared-config isolation lock:** `VERIFIED` (8/8 variant lock files checked)

## 2. Master Leaderboard (`baseline` + 7 Candidate Blocks)

| Rank | Variant | Family | Episodes | SR (%) | Δ SR vs. Baseline | SPL (%) | Δ SPL vs. Baseline | Soft-SPL (%) | Mean Steps | Mean VLM Calls | Mean Clusters | Mean Clustering Latency (ms) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ref | `baseline` | Baseline | 500/500 | 54.00% | — | 24.21% | — | 27.80% | 296.8 | 28.01 | 9.75 | 144.136 |
| 1 | `cognav_cc` | Published | 500/500 | 55.80% | +1.80 pp | 24.19% | -0.03 pp | 27.62% | 299.1 | 28.83 | 7.63 | 111.687 |
| 2 | `opening_visit` | Local | 500/500 | 55.60% | +1.60 pp | 24.57% | +0.35 pp | 27.85% | 296.3 | 25.41 | 6.62 | 113.732 |
| 3 | `opening_view` | Local | 500/500 | 54.20% | +0.20 pp | 24.51% | +0.30 pp | 28.30% | 299.7 | 37.86 | 9.47 | 109.736 |
| 4 | `vlfm_contour` | Published | 500/500 | 54.20% | +0.20 pp | 23.44% | -0.77 pp | 26.59% | 302.6 | 64.94 | 20.69 | 108.446 |
| 5 | `body_visit` | Local | 500/500 | 53.80% | -0.20 pp | 23.80% | -0.42 pp | 27.58% | 298.4 | 26.36 | 6.48 | 114.865 |
| 6 | `apexnav_pca` | Published | 500/500 | 53.80% | -0.20 pp | 23.71% | -0.51 pp | 27.42% | 299.9 | 75.85 | 21.90 | 105.568 |
| 7 | `strive_dbscan` | Published | 500/500 | 53.20% | -0.80 pp | 22.85% | -1.37 pp | 26.48% | 300.8 | 23.86 | 7.30 | 110.469 |

## 3. Paired Episode-Level Win/Loss & Statistical Significance (vs. `baseline`)

Exact 1:1 pairing on `(scene_id, episode_id)`. **Improvements** count episodes where `baseline` failed and the candidate succeeded (`n_01`); **Regressions** count episodes where `baseline` succeeded and the candidate failed (`n_10`). McNemar p-values use the exact two-sided binomial test on `(n_01, n_10)`. Bootstrap 95% CIs use `10,000` deterministic paired resamples (seed `20261210`).

| Candidate | Paired N | Improvements (0→1) | Regressions (1→0) | Net Δ Wins | McNemar p (SR) | Δ SR 95% CI | Mutual Solved | SPL Wins / Losses / Ties (Mutual) | Δ SPL 95% CI |
|---|---:|---:|---:|---:|---:|---|---:|---|---|
| `vlfm_contour` | 500 | +34 | -33 | +1 | 1.0000 | [-3.00, +3.40] pp | 237 | 86 / 86 / 65 | [-2.76, +1.22] pp |
| `apexnav_pca` | 500 | +30 | -31 | -1 | 1.0000 | [-3.20, +2.80] pp | 239 | 98 / 85 / 56 | [-2.26, +1.25] pp |
| `cognav_cc` | 500 | +35 | -26 | +9 | 0.3057 | [-1.20, +4.80] pp | 244 | 74 / 81 / 89 | [-1.67, +1.54] pp |
| `strive_dbscan` | 500 | +21 | -25 | -4 | 0.6587 | [-3.40, +1.80] pp | 245 | 89 / 96 / 60 | [-3.07, +0.33] pp |
| `opening_visit` | 500 | +39 | -31 | +8 | 0.4030 | [-1.60, +4.80] pp | 239 | 97 / 81 / 61 | [-1.54, +2.16] pp |
| `opening_view` | 500 | +27 | -26 | +1 | 1.0000 | [-2.60, +3.00] pp | 244 | 100 / 88 / 56 | [-1.47, +1.98] pp |
| `body_visit` | 500 | +28 | -29 | -1 | 1.0000 | [-3.20, +2.80] pp | 241 | 98 / 87 / 56 | [-2.27, +1.34] pp |

### Sample Paired Episode Flips

- **`vlfm_contour`:** top improvements (34 total): `2azQ1b91cZZ/000008`, `2azQ1b91cZZ/000107`, `2azQ1b91cZZ/000151`, `2azQ1b91cZZ/000164`, `2azQ1b91cZZ/000167` | top regressions (33 total): `2azQ1b91cZZ/000130`, `2azQ1b91cZZ/000133`, `2azQ1b91cZZ/000142`, `2azQ1b91cZZ/000168`, `2azQ1b91cZZ/000176`
- **`apexnav_pca`:** top improvements (30 total): `2azQ1b91cZZ/000008`, `2azQ1b91cZZ/000107`, `2azQ1b91cZZ/000125`, `2azQ1b91cZZ/000146`, `2azQ1b91cZZ/000162` | top regressions (31 total): `2azQ1b91cZZ/000133`, `2azQ1b91cZZ/000166`, `2azQ1b91cZZ/000170`, `2azQ1b91cZZ/000176`, `2azQ1b91cZZ/000197`
- **`cognav_cc`:** top improvements (35 total): `2azQ1b91cZZ/000008`, `2azQ1b91cZZ/000107`, `2azQ1b91cZZ/000125`, `2azQ1b91cZZ/000146`, `2azQ1b91cZZ/000162` | top regressions (26 total): `2azQ1b91cZZ/000150`, `2azQ1b91cZZ/000172`, `2azQ1b91cZZ/000197`, `8194nk5LbLH/000041`, `8194nk5LbLH/000193`
- **`strive_dbscan`:** top improvements (21 total): `2azQ1b91cZZ/000008`, `2azQ1b91cZZ/000107`, `2azQ1b91cZZ/000125`, `2azQ1b91cZZ/000162`, `2azQ1b91cZZ/000167` | top regressions (25 total): `2azQ1b91cZZ/000166`, `2azQ1b91cZZ/000172`, `2azQ1b91cZZ/000176`, `2azQ1b91cZZ/000197`, `2azQ1b91cZZ/000199`
- **`opening_visit`:** top improvements (39 total): `2azQ1b91cZZ/000008`, `2azQ1b91cZZ/000107`, `2azQ1b91cZZ/000125`, `2azQ1b91cZZ/000146`, `2azQ1b91cZZ/000162` | top regressions (31 total): `2azQ1b91cZZ/000150`, `2azQ1b91cZZ/000168`, `2azQ1b91cZZ/000170`, `2azQ1b91cZZ/000172`, `2azQ1b91cZZ/000176`
- **`opening_view`:** top improvements (27 total): `2azQ1b91cZZ/000151`, `2azQ1b91cZZ/000167`, `2azQ1b91cZZ/000184`, `2azQ1b91cZZ/000193`, `8194nk5LbLH/000042` | top regressions (26 total): `2azQ1b91cZZ/000105`, `2azQ1b91cZZ/000170`, `2azQ1b91cZZ/000172`, `2azQ1b91cZZ/000176`, `2azQ1b91cZZ/000197`
- **`body_visit`:** top improvements (28 total): `2azQ1b91cZZ/000107`, `2azQ1b91cZZ/000125`, `2azQ1b91cZZ/000146`, `2azQ1b91cZZ/000151`, `2azQ1b91cZZ/000162` | top regressions (29 total): `2azQ1b91cZZ/000105`, `2azQ1b91cZZ/000133`, `2azQ1b91cZZ/000150`, `2azQ1b91cZZ/000166`, `2azQ1b91cZZ/000170`

## 4. Scene & Goal Category Breakdown (`SR% / SPL%`)

### 4.1 By MP3D Scene

| Scene | N | `baseline` | `vlfm_contour` | `apexnav_pca` | `cognav_cc` | `strive_dbscan` | `opening_visit` | `opening_view` | `body_visit` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2azQ1b91cZZ` | 46 | 47.8 / 21.5 | 52.2 / 26.1 | 47.8 / 19.5 | 60.9 / 25.5 | 50.0 / 26.4 | 54.3 / 26.9 | 45.7 / 23.6 | 50.0 / 20.4 |
| `8194nk5LbLH` | 46 | 30.4 / 14.3 | 30.4 / 15.6 | 30.4 / 16.2 | 30.4 / 14.3 | 30.4 / 12.4 | 34.8 / 14.6 | 34.8 / 14.5 | 34.8 / 16.2 |
| `EU6Fwq7SyZv` | 45 | 48.9 / 17.7 | 51.1 / 16.0 | 46.7 / 16.1 | 48.9 / 17.2 | 46.7 / 16.9 | 44.4 / 17.1 | 44.4 / 17.4 | 48.9 / 17.2 |
| `QUCTc6BB5sX` | 45 | 55.6 / 23.0 | 44.4 / 18.0 | 51.1 / 20.3 | 51.1 / 18.8 | 48.9 / 20.7 | 62.2 / 23.5 | 51.1 / 23.9 | 46.7 / 17.9 |
| `TbHJrupSAjP` | 46 | 58.7 / 26.6 | 56.5 / 21.8 | 58.7 / 21.8 | 58.7 / 25.4 | 52.2 / 20.3 | 56.5 / 24.1 | 52.2 / 20.6 | 54.3 / 24.7 |
| `X7HyMhZNoso` | 46 | 21.7 / 12.0 | 21.7 / 10.9 | 17.4 / 9.3 | 23.9 / 11.0 | 19.6 / 11.2 | 17.4 / 7.4 | 23.9 / 12.0 | 15.2 / 8.3 |
| `Z6MFQCViBuw` | 45 | 64.4 / 28.8 | 57.8 / 24.7 | 60.0 / 25.9 | 71.1 / 30.3 | 60.0 / 25.1 | 64.4 / 26.8 | 66.7 / 28.5 | 66.7 / 29.5 |
| `oLBMNvg9in8` | 46 | 50.0 / 20.8 | 60.9 / 24.5 | 58.7 / 26.3 | 56.5 / 25.5 | 56.5 / 21.8 | 58.7 / 27.4 | 58.7 / 25.3 | 52.2 / 24.5 |
| `pLe4wQe7qrG` | 45 | 100.0 / 45.0 | 100.0 / 41.6 | 100.0 / 45.3 | 100.0 / 42.7 | 100.0 / 41.1 | 100.0 / 44.3 | 100.0 / 45.2 | 100.0 / 45.0 |
| `x8F5xyUWy9e` | 45 | 44.4 / 22.6 | 51.1 / 24.0 | 48.9 / 22.6 | 44.4 / 22.2 | 44.4 / 18.5 | 51.1 / 24.4 | 46.7 / 23.2 | 53.3 / 24.0 |
| `zsNo4HB9uLZ` | 45 | 73.3 / 34.6 | 71.1 / 35.0 | 73.3 / 38.0 | 68.9 / 33.7 | 77.8 / 37.5 | 68.9 / 34.2 | 73.3 / 36.1 | 71.1 / 34.6 |

### 4.2 By Goal Category

| Category | N | `baseline` | `vlfm_contour` | `apexnav_pca` | `cognav_cc` | `strive_dbscan` | `opening_visit` | `opening_view` | `body_visit` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bathtub` | 9 | 55.6 / 19.2 | 44.4 / 28.0 | 33.3 / 18.7 | 44.4 / 22.4 | 66.7 / 39.9 | 66.7 / 30.9 | 66.7 / 31.2 | 44.4 / 27.2 |
| `bed` | 27 | 25.9 / 12.7 | 33.3 / 12.1 | 29.6 / 9.1 | 25.9 / 12.1 | 29.6 / 12.5 | 33.3 / 14.2 | 33.3 / 16.2 | 29.6 / 13.4 |
| `cabinet` | 31 | 61.3 / 30.2 | 58.1 / 25.0 | 61.3 / 27.5 | 67.7 / 33.8 | 61.3 / 27.0 | 64.5 / 31.0 | 54.8 / 25.9 | 58.1 / 28.7 |
| `chair` | 31 | 64.5 / 28.3 | 64.5 / 29.3 | 64.5 / 30.4 | 67.7 / 30.0 | 61.3 / 28.8 | 64.5 / 33.8 | 64.5 / 26.3 | 64.5 / 31.9 |
| `chest_of_drawers` | 24 | 58.3 / 28.8 | 62.5 / 27.3 | 54.2 / 23.3 | 62.5 / 21.8 | 58.3 / 20.7 | 58.3 / 25.4 | 62.5 / 26.2 | 62.5 / 28.6 |
| `clothes` | 16 | 50.0 / 21.6 | 56.2 / 30.5 | 50.0 / 20.7 | 50.0 / 17.9 | 43.8 / 18.5 | 56.2 / 22.4 | 43.8 / 19.5 | 43.8 / 19.3 |
| `counter` | 25 | 56.0 / 26.0 | 48.0 / 22.6 | 48.0 / 21.2 | 56.0 / 26.5 | 52.0 / 23.8 | 60.0 / 30.4 | 52.0 / 26.2 | 52.0 / 25.0 |
| `cushion` | 22 | 72.7 / 34.5 | 77.3 / 29.9 | 81.8 / 34.6 | 77.3 / 30.9 | 77.3 / 33.3 | 77.3 / 38.4 | 63.6 / 29.0 | 72.7 / 28.7 |
| `fireplace` | 13 | 23.1 / 8.6 | 53.8 / 22.1 | 46.2 / 20.4 | 53.8 / 21.8 | 38.5 / 15.7 | 61.5 / 21.5 | 38.5 / 14.7 | 69.2 / 29.9 |
| `gym_equipment` | 11 | 18.2 / 8.7 | 9.1 / 0.4 | 27.3 / 6.1 | 9.1 / 2.2 | 27.3 / 13.0 | 27.3 / 7.3 | 27.3 / 7.6 | 18.2 / 9.4 |
| `picture` | 28 | 42.9 / 15.9 | 35.7 / 15.3 | 46.4 / 14.9 | 46.4 / 18.7 | 39.3 / 11.8 | 50.0 / 17.1 | 50.0 / 18.8 | 46.4 / 16.5 |
| `plant` | 27 | 48.1 / 27.4 | 37.0 / 19.9 | 48.1 / 26.7 | 44.4 / 23.8 | 44.4 / 28.6 | 44.4 / 23.6 | 44.4 / 23.7 | 44.4 / 22.8 |
| `seating` | 30 | 63.3 / 15.3 | 66.7 / 19.7 | 60.0 / 16.3 | 66.7 / 17.5 | 63.3 / 17.0 | 63.3 / 16.6 | 63.3 / 20.7 | 70.0 / 21.0 |
| `shower` | 32 | 65.6 / 35.1 | 71.9 / 35.4 | 71.9 / 37.7 | 68.8 / 32.8 | 65.6 / 31.9 | 68.8 / 34.2 | 68.8 / 38.7 | 62.5 / 33.7 |
| `sink` | 25 | 60.0 / 21.8 | 76.0 / 27.1 | 64.0 / 28.1 | 68.0 / 26.0 | 56.0 / 22.4 | 64.0 / 21.5 | 68.0 / 28.5 | 64.0 / 20.2 |
| `sofa` | 29 | 44.8 / 24.8 | 44.8 / 21.7 | 37.9 / 17.0 | 48.3 / 24.7 | 37.9 / 18.9 | 37.9 / 20.8 | 48.3 / 25.3 | 37.9 / 18.1 |
| `stool` | 23 | 69.6 / 27.7 | 43.5 / 24.4 | 43.5 / 20.0 | 56.5 / 26.0 | 56.5 / 25.5 | 60.9 / 26.2 | 52.2 / 21.2 | 56.5 / 27.9 |
| `table` | 44 | 79.5 / 42.2 | 79.5 / 36.8 | 79.5 / 41.0 | 79.5 / 41.9 | 79.5 / 35.5 | 79.5 / 39.2 | 77.3 / 40.9 | 81.8 / 38.4 |
| `toilet` | 20 | 35.0 / 12.1 | 35.0 / 12.0 | 40.0 / 18.1 | 30.0 / 10.2 | 40.0 / 16.4 | 20.0 / 4.6 | 40.0 / 16.7 | 25.0 / 9.3 |
| `towel` | 25 | 40.0 / 12.3 | 44.0 / 14.6 | 44.0 / 15.9 | 44.0 / 12.0 | 40.0 / 11.8 | 36.0 / 13.1 | 36.0 / 11.4 | 36.0 / 10.5 |
| `tv_monitor` | 8 | 12.5 / 6.3 | 12.5 / 2.7 | 12.5 / 10.2 | 12.5 / 9.6 | 12.5 / 2.8 | 12.5 / 10.2 | 12.5 / 4.0 | 12.5 / 9.3 |

## 5. Failure Mode & Efficiency Diagnostics

### 5.1 Termination Reasons & Failure Modes

| Variant | Episodes | Failed STOPs | Agent Errors | `step_limit` | `stop` |
|---|---:|---:|---:|---:|---:|
| `baseline` | 500 | 29 | 0 | 201 (40.2%) | 299 (59.8%) |
| `vlfm_contour` | 500 | 24 | 0 | 205 (41.0%) | 295 (59.0%) |
| `apexnav_pca` | 500 | 30 | 0 | 201 (40.2%) | 299 (59.8%) |
| `cognav_cc` | 500 | 28 | 0 | 193 (38.6%) | 307 (61.4%) |
| `strive_dbscan` | 500 | 35 | 0 | 199 (39.8%) | 301 (60.2%) |
| `opening_visit` | 500 | 28 | 0 | 194 (38.8%) | 306 (61.2%) |
| `opening_view` | 500 | 27 | 0 | 202 (40.4%) | 298 (59.6%) |
| `body_visit` | 500 | 31 | 0 | 200 (40.0%) | 300 (60.0%) |

### 5.2 Backtracking, Oscillation & VLM Efficiency

| Variant | Mean DTG (m) | Revisits (0.5m) | Turn Reversals | Consec. Same Turns | No-Progress Steps | Path/Shortest (Solved) | VLM / 100 Steps | VLM / Success | Mean Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 6.42 | 23.38 | 6.48 | 60.88 | 57.33 | 3.42 | 9.44 | 51.88 | 97.51 |
| `vlfm_contour` | 6.46 | 23.96 | 9.10 | 61.75 | 62.98 | 3.43 | 21.46 | 119.82 | 109.62 |
| `apexnav_pca` | 6.36 | 23.03 | 10.00 | 61.27 | 60.76 | 3.44 | 25.29 | 140.98 | 115.26 |
| `cognav_cc` | 5.84 | 23.67 | 6.80 | 62.41 | 58.64 | 3.40 | 9.64 | 51.66 | 89.78 |
| `strive_dbscan` | 6.25 | 23.78 | 8.68 | 62.12 | 61.64 | 3.27 | 7.93 | 44.85 | 85.98 |
| `opening_visit` | 5.86 | 23.87 | 6.94 | 62.20 | 59.26 | 3.47 | 8.57 | 45.70 | 87.57 |
| `opening_view` | 5.82 | 23.07 | 8.00 | 62.85 | 59.58 | 3.29 | 12.64 | 69.86 | 93.39 |
| `body_visit` | 6.09 | 25.18 | 6.33 | 61.69 | 58.11 | 3.65 | 8.83 | 48.99 | 89.14 |

## 6. Engineering Verdict & Recommendation

### Ranked Candidate Summary (vs. `baseline`)

1. **`cognav_cc`** (Published): SR 55.80% (+1.80 pp), SPL 24.19% (-0.03 pp), net +9 episodes (+35/-26), VLM calls +0.81/ep, clustering -32.449 ms/step — _not statistically significant at α=0.05_.
2. **`opening_visit`** (Local): SR 55.60% (+1.60 pp), SPL 24.57% (+0.35 pp), net +8 episodes (+39/-31), VLM calls -2.60/ep, clustering -30.404 ms/step — _not statistically significant at α=0.05_.
3. **`opening_view`** (Local): SR 54.20% (+0.20 pp), SPL 24.51% (+0.30 pp), net +1 episodes (+27/-26), VLM calls +9.85/ep, clustering -34.399 ms/step — _not statistically significant at α=0.05_.
4. **`vlfm_contour`** (Published): SR 54.20% (+0.20 pp), SPL 23.44% (-0.77 pp), net +1 episodes (+34/-33), VLM calls +36.93/ep, clustering -35.690 ms/step — _not statistically significant at α=0.05_.
5. **`body_visit`** (Local): SR 53.80% (-0.20 pp), SPL 23.80% (-0.42 pp), net -1 episodes (+28/-29), VLM calls -1.66/ep, clustering -29.270 ms/step — _not statistically significant at α=0.05_.
6. **`apexnav_pca`** (Published): SR 53.80% (-0.20 pp), SPL 23.71% (-0.51 pp), net -1 episodes (+30/-31), VLM calls +47.83/ep, clustering -38.567 ms/step — _not statistically significant at α=0.05_.
7. **`strive_dbscan`** (Published): SR 53.20% (-0.80 pp), SPL 22.85% (-1.37 pp), net -4 episodes (+21/-25), VLM calls -4.16/ep, clustering -33.666 ms/step — _not statistically significant at α=0.05_.

### Concrete Recommendation

- **Keep `baseline` as default for now; `cognav_cc` shows a positive directional signal** (Δ SR = +1.80 pp, Δ SPL = -0.03 pp), but the difference did not reach α=0.05 significance on 500 paired episodes (McNemar p=0.3057). Inspect the regressed episodes above before deciding whether to iterate on `cognav_cc` or expand to the full 2,195-episode split.
