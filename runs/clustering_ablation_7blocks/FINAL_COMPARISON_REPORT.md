# 7-Block Frontier Clustering Ablation — Final Comparison Report

## 1. Run Provenance & Episode Lock Audit

- **Run directory:** `/home/user1/GIT/TheAgency.worktrees/copilot-worktree-2026-12-09T07-27-04-b4b4/runs/clustering_ablation_7blocks`
- **Locked manifest:** `mp3d_v1` / `val` (seed `20261210`, `500` episodes across `11` scenes and `21` categories)
- **Manifest SHA-256:** `e93e007b372fb786bcae15a2417f3779b629ac920f4974900e301fc359cbe574`
- **Complete (all 8 variants × 500 episodes):** `True`
- **Shared-config isolation lock:** `VERIFIED` (8/8 variant lock files checked)

## 2. Master Leaderboard (`baseline` + 7 Candidate Blocks)

| Rank | Variant | Family | Episodes | SR (%) | Δ SR vs. Baseline | SPL (%) | Δ SPL vs. Baseline | Soft-SPL (%) | Mean Steps | Mean VLM Calls | Mean Clusters | Mean Clustering Latency (ms) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ref | `baseline` | Baseline | 500/500 | 22.40% | — | 9.06% | — | 15.35% | 298.2 | 27.11 | 9.14 | 133.045 |
| 1 | `opening_view` | Local | 500/500 | 25.00% | +2.60 pp | 9.59% | +0.53 pp | 15.62% | 300.3 | 37.75 | 8.91 | 99.819 |
| 2 | `cognav_cc` | Published | 500/500 | 24.00% | +1.60 pp | 9.83% | +0.77 pp | 16.52% | 302.3 | 29.18 | 7.03 | 99.338 |
| 3 | `vlfm_contour` | Published | 500/500 | 24.00% | +1.60 pp | 8.72% | -0.34 pp | 15.09% | 296.7 | 67.33 | 19.83 | 99.059 |
| 4 | `opening_visit` | Local | 500/500 | 23.80% | +1.40 pp | 9.52% | +0.45 pp | 16.28% | 289.6 | 24.84 | 6.22 | 100.629 |
| 5 | `apexnav_pca` | Published | 500/500 | 23.00% | +0.60 pp | 9.53% | +0.47 pp | 15.71% | 297.5 | 75.63 | 20.51 | 97.188 |
| 6 | `strive_dbscan` | Published | 500/500 | 22.60% | +0.20 pp | 8.86% | -0.21 pp | 14.75% | 299.3 | 23.12 | 6.76 | 99.198 |
| 7 | `body_visit` | Local | 500/500 | 22.60% | +0.20 pp | 8.69% | -0.37 pp | 15.08% | 298.0 | 26.28 | 6.19 | 101.800 |

## 3. Paired Episode-Level Win/Loss & Statistical Significance (vs. `baseline`)

Exact 1:1 pairing on `(scene_id, episode_id)`. **Improvements** count episodes where `baseline` failed and the candidate succeeded (`n_01`); **Regressions** count episodes where `baseline` succeeded and the candidate failed (`n_10`). McNemar p-values use the exact two-sided binomial test on `(n_01, n_10)`. Bootstrap 95% CIs use `10,000` deterministic paired resamples (seed `20261210`).

| Candidate | Paired N | Improvements (0→1) | Regressions (1→0) | Net Δ Wins | McNemar p (SR) | Δ SR 95% CI | Mutual Solved | SPL Wins / Losses / Ties (Mutual) | Δ SPL 95% CI |
|---|---:|---:|---:|---:|---:|---|---:|---|---|
| `vlfm_contour` | 500 | +33 | -25 | +8 | 0.3581 | [-1.40, +4.60] pp | 87 | 37 / 35 / 15 | [-1.83, +1.10] pp |
| `apexnav_pca` | 500 | +33 | -30 | +3 | 0.8013 | [-2.40, +3.80] pp | 82 | 38 / 35 / 9 | [-1.13, +2.07] pp |
| `cognav_cc` | 500 | +31 | -23 | +8 | 0.3409 | [-1.20, +4.60] pp | 89 | 37 / 24 / 28 | [-0.51, +2.08] pp |
| `strive_dbscan` | 500 | +28 | -27 | +1 | 1.0000 | [-2.60, +3.20] pp | 85 | 31 / 38 / 16 | [-1.60, +1.15] pp |
| `opening_visit` | 500 | +32 | -25 | +7 | 0.4270 | [-1.60, +4.40] pp | 87 | 41 / 33 / 13 | [-1.09, +1.98] pp |
| `opening_view` | 500 | +39 | -26 | +13 | 0.1360 | [-0.60, +5.80] pp | 86 | 34 / 39 / 13 | [-1.01, +2.04] pp |
| `body_visit` | 500 | +31 | -30 | +1 | 1.0000 | [-2.80, +3.20] pp | 82 | 35 / 34 / 13 | [-1.93, +1.22] pp |

### Sample Paired Episode Flips

- **`vlfm_contour`:** top improvements (33 total): `2azQ1b91cZZ/000036`, `2azQ1b91cZZ/000107`, `2azQ1b91cZZ/000170`, `2azQ1b91cZZ/000171`, `8194nk5LbLH/000170` | top regressions (25 total): `2azQ1b91cZZ/000095`, `2azQ1b91cZZ/000166`, `2azQ1b91cZZ/000182`, `8194nk5LbLH/000042`, `EU6Fwq7SyZv/000020`
- **`apexnav_pca`:** top improvements (33 total): `2azQ1b91cZZ/000008`, `2azQ1b91cZZ/000036`, `2azQ1b91cZZ/000123`, `2azQ1b91cZZ/000167`, `2azQ1b91cZZ/000170` | top regressions (30 total): `2azQ1b91cZZ/000105`, `2azQ1b91cZZ/000166`, `2azQ1b91cZZ/000168`, `8194nk5LbLH/000042`, `8194nk5LbLH/000043`
- **`cognav_cc`:** top improvements (31 total): `2azQ1b91cZZ/000008`, `2azQ1b91cZZ/000107`, `2azQ1b91cZZ/000123`, `2azQ1b91cZZ/000167`, `8194nk5LbLH/000130` | top regressions (23 total): `2azQ1b91cZZ/000168`, `EU6Fwq7SyZv/000020`, `QUCTc6BB5sX/000062`, `QUCTc6BB5sX/000078`, `QUCTc6BB5sX/000081`
- **`strive_dbscan`:** top improvements (28 total): `2azQ1b91cZZ/000123`, `2azQ1b91cZZ/000125`, `2azQ1b91cZZ/000172`, `8194nk5LbLH/000168`, `EU6Fwq7SyZv/000035` | top regressions (27 total): `2azQ1b91cZZ/000168`, `8194nk5LbLH/000043`, `EU6Fwq7SyZv/000020`, `QUCTc6BB5sX/000069`, `QUCTc6BB5sX/000078`
- **`opening_visit`:** top improvements (32 total): `2azQ1b91cZZ/000008`, `2azQ1b91cZZ/000107`, `2azQ1b91cZZ/000170`, `8194nk5LbLH/000130`, `8194nk5LbLH/000168` | top regressions (25 total): `2azQ1b91cZZ/000105`, `2azQ1b91cZZ/000166`, `2azQ1b91cZZ/000182`, `8194nk5LbLH/000042`, `8194nk5LbLH/000180`
- **`opening_view`:** top improvements (39 total): `2azQ1b91cZZ/000008`, `2azQ1b91cZZ/000036`, `2azQ1b91cZZ/000107`, `2azQ1b91cZZ/000130`, `2azQ1b91cZZ/000167` | top regressions (26 total): `2azQ1b91cZZ/000105`, `2azQ1b91cZZ/000166`, `2azQ1b91cZZ/000182`, `8194nk5LbLH/000043`, `EU6Fwq7SyZv/000020`
- **`body_visit`:** top improvements (31 total): `2azQ1b91cZZ/000036`, `2azQ1b91cZZ/000107`, `2azQ1b91cZZ/000123`, `2azQ1b91cZZ/000151`, `EU6Fwq7SyZv/000035` | top regressions (30 total): `2azQ1b91cZZ/000105`, `2azQ1b91cZZ/000166`, `2azQ1b91cZZ/000168`, `2azQ1b91cZZ/000182`, `8194nk5LbLH/000042`

## 4. Scene & Goal Category Breakdown (`SR% / SPL%`)

### 4.1 By MP3D Scene

| Scene | N | `baseline` | `vlfm_contour` | `apexnav_pca` | `cognav_cc` | `strive_dbscan` | `opening_visit` | `opening_view` | `body_visit` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2azQ1b91cZZ` | 46 | 19.6 / 10.5 | 21.7 / 11.6 | 28.3 / 13.9 | 26.1 / 13.1 | 23.9 / 12.3 | 19.6 / 12.7 | 26.1 / 13.9 | 19.6 / 10.9 |
| `8194nk5LbLH` | 46 | 13.0 / 4.5 | 13.0 / 4.0 | 15.2 / 5.9 | 17.4 / 4.7 | 13.0 / 2.6 | 15.2 / 4.3 | 15.2 / 3.8 | 10.9 / 4.5 |
| `EU6Fwq7SyZv` | 45 | 17.8 / 6.1 | 20.0 / 6.0 | 15.6 / 5.4 | 22.2 / 7.6 | 22.2 / 7.9 | 24.4 / 9.0 | 20.0 / 6.0 | 20.0 / 7.0 |
| `QUCTc6BB5sX` | 45 | 26.7 / 13.2 | 17.8 / 7.5 | 20.0 / 11.2 | 13.3 / 6.3 | 17.8 / 9.5 | 22.2 / 10.5 | 17.8 / 8.5 | 26.7 / 12.3 |
| `TbHJrupSAjP` | 46 | 23.9 / 13.0 | 26.1 / 12.8 | 23.9 / 11.4 | 28.3 / 16.3 | 26.1 / 14.4 | 23.9 / 11.2 | 34.8 / 16.1 | 23.9 / 11.9 |
| `X7HyMhZNoso` | 46 | 8.7 / 4.3 | 8.7 / 5.5 | 10.9 / 4.9 | 8.7 / 4.7 | 8.7 / 4.5 | 8.7 / 4.6 | 8.7 / 5.0 | 8.7 / 4.1 |
| `Z6MFQCViBuw` | 45 | 15.6 / 6.4 | 24.4 / 8.0 | 22.2 / 10.4 | 20.0 / 6.7 | 20.0 / 8.7 | 22.2 / 7.6 | 22.2 / 9.7 | 20.0 / 6.0 |
| `oLBMNvg9in8` | 46 | 30.4 / 9.7 | 37.0 / 11.0 | 28.3 / 10.4 | 34.8 / 11.7 | 28.3 / 7.8 | 30.4 / 11.5 | 34.8 / 11.4 | 26.1 / 9.6 |
| `pLe4wQe7qrG` | 45 | 44.4 / 10.3 | 57.8 / 10.7 | 44.4 / 9.4 | 44.4 / 10.0 | 44.4 / 7.6 | 48.9 / 11.0 | 53.3 / 12.7 | 55.6 / 12.2 |
| `x8F5xyUWy9e` | 45 | 13.3 / 5.1 | 15.6 / 8.2 | 15.6 / 6.5 | 17.8 / 10.4 | 15.6 / 7.1 | 17.8 / 9.6 | 13.3 / 6.6 | 17.8 / 7.4 |
| `zsNo4HB9uLZ` | 45 | 33.3 / 16.6 | 22.2 / 10.6 | 28.9 / 15.6 | 31.1 / 16.6 | 28.9 / 15.0 | 28.9 / 12.8 | 28.9 / 11.6 | 20.0 / 9.8 |

### 4.2 By Goal Category

| Category | N | `baseline` | `vlfm_contour` | `apexnav_pca` | `cognav_cc` | `strive_dbscan` | `opening_visit` | `opening_view` | `body_visit` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bathtub` | 9 | 22.2 / 7.9 | 44.4 / 23.6 | 55.6 / 25.3 | 22.2 / 9.3 | 44.4 / 20.7 | 44.4 / 19.5 | 33.3 / 14.6 | 44.4 / 21.3 |
| `bed` | 27 | 18.5 / 10.5 | 18.5 / 7.5 | 18.5 / 6.2 | 29.6 / 12.8 | 14.8 / 5.8 | 25.9 / 11.0 | 29.6 / 11.8 | 29.6 / 10.5 |
| `cabinet` | 31 | 22.6 / 7.1 | 19.4 / 6.5 | 32.3 / 11.5 | 25.8 / 11.4 | 16.1 / 6.1 | 32.3 / 12.9 | 19.4 / 7.9 | 16.1 / 6.6 |
| `chair` | 31 | 61.3 / 26.1 | 58.1 / 21.8 | 54.8 / 24.8 | 64.5 / 27.6 | 61.3 / 28.2 | 54.8 / 26.4 | 58.1 / 23.5 | 61.3 / 26.0 |
| `chest_of_drawers` | 24 | 8.3 / 4.4 | 8.3 / 3.6 | 8.3 / 4.3 | 12.5 / 4.7 | 8.3 / 4.4 | 8.3 / 3.1 | 12.5 / 6.5 | 8.3 / 2.9 |
| `clothes` | 16 | 6.2 / 1.4 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `counter` | 25 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `cushion` | 22 | 45.5 / 25.3 | 45.5 / 20.9 | 45.5 / 23.1 | 45.5 / 24.0 | 54.5 / 29.6 | 40.9 / 23.8 | 54.5 / 24.6 | 45.5 / 25.0 |
| `fireplace` | 13 | 7.7 / 1.7 | 7.7 / 4.1 | 0.0 / 0.0 | 7.7 / 1.0 | 0.0 / 0.0 | 0.0 / 0.0 | 7.7 / 1.2 | 0.0 / 0.0 |
| `gym_equipment` | 11 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `picture` | 28 | 14.3 / 5.7 | 7.1 / 3.1 | 7.1 / 4.1 | 10.7 / 4.4 | 7.1 / 2.3 | 7.1 / 3.2 | 7.1 / 2.3 | 10.7 / 3.9 |
| `plant` | 27 | 25.9 / 10.0 | 25.9 / 12.6 | 22.2 / 10.8 | 29.6 / 13.3 | 29.6 / 12.3 | 29.6 / 14.6 | 33.3 / 15.7 | 29.6 / 17.4 |
| `seating` | 30 | 40.0 / 10.5 | 43.3 / 8.8 | 46.7 / 11.2 | 43.3 / 11.2 | 36.7 / 7.6 | 43.3 / 7.2 | 46.7 / 9.9 | 46.7 / 11.2 |
| `shower` | 32 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `sink` | 25 | 36.0 / 18.6 | 36.0 / 17.2 | 36.0 / 16.1 | 52.0 / 27.4 | 40.0 / 21.1 | 32.0 / 14.1 | 28.0 / 10.7 | 28.0 / 10.9 |
| `sofa` | 29 | 17.2 / 10.1 | 24.1 / 12.1 | 27.6 / 18.1 | 20.7 / 12.8 | 20.7 / 10.4 | 17.2 / 10.3 | 27.6 / 15.1 | 20.7 / 12.1 |
| `stool` | 23 | 17.4 / 7.1 | 8.7 / 1.6 | 13.0 / 4.3 | 17.4 / 4.0 | 8.7 / 3.0 | 26.1 / 7.7 | 8.7 / 3.3 | 8.7 / 3.9 |
| `table` | 44 | 31.8 / 9.1 | 52.3 / 12.3 | 31.8 / 10.2 | 31.8 / 8.4 | 38.6 / 9.1 | 36.4 / 12.2 | 45.5 / 15.2 | 43.2 / 9.3 |
| `toilet` | 20 | 30.0 / 9.4 | 35.0 / 12.7 | 30.0 / 15.3 | 30.0 / 10.5 | 40.0 / 12.3 | 25.0 / 8.0 | 35.0 / 12.8 | 15.0 / 5.0 |
| `towel` | 25 | 12.0 / 5.4 | 12.0 / 3.4 | 12.0 / 2.7 | 0.0 / 0.0 | 8.0 / 3.1 | 24.0 / 6.5 | 16.0 / 5.7 | 8.0 / 1.0 |
| `tv_monitor` | 8 | 12.5 / 6.3 | 12.5 / 10.0 | 12.5 / 5.5 | 12.5 / 9.4 | 12.5 / 3.3 | 12.5 / 10.1 | 12.5 / 4.0 | 12.5 / 9.3 |

## 5. Failure Mode & Efficiency Diagnostics

### 5.1 Termination Reasons & Failure Modes

| Variant | Episodes | Failed STOPs | Agent Errors | `step_limit` | `stop` |
|---|---:|---:|---:|---:|---:|
| `baseline` | 500 | 173 | 0 | 215 (43.0%) | 285 (57.0%) |
| `vlfm_contour` | 500 | 161 | 0 | 219 (43.8%) | 281 (56.2%) |
| `apexnav_pca` | 500 | 167 | 0 | 218 (43.6%) | 282 (56.4%) |
| `cognav_cc` | 500 | 156 | 0 | 224 (44.8%) | 276 (55.2%) |
| `strive_dbscan` | 500 | 172 | 0 | 215 (43.0%) | 285 (57.0%) |
| `opening_visit` | 500 | 168 | 0 | 213 (42.6%) | 287 (57.4%) |
| `opening_view` | 500 | 155 | 0 | 220 (44.0%) | 280 (56.0%) |
| `body_visit` | 500 | 165 | 0 | 222 (44.4%) | 278 (55.6%) |

### 5.2 Backtracking, Oscillation & VLM Efficiency

| Variant | Mean DTG (m) | Revisits (0.5m) | Turn Reversals | Consec. Same Turns | No-Progress Steps | Path/Shortest (Solved) | VLM / 100 Steps | VLM / Success | Mean Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 8.22 | 28.37 | 9.54 | 60.81 | 61.09 | 4.52 | 9.09 | 121.04 | 97.85 |
| `vlfm_contour` | 8.26 | 25.43 | 12.03 | 60.36 | 63.97 | 5.00 | 22.69 | 280.53 | 106.90 |
| `apexnav_pca` | 7.88 | 25.88 | 11.75 | 62.08 | 64.23 | 4.30 | 25.42 | 328.83 | 111.64 |
| `cognav_cc` | 7.97 | 28.63 | 9.61 | 61.86 | 62.60 | 4.62 | 9.65 | 121.58 | 90.37 |
| `strive_dbscan` | 8.18 | 28.54 | 7.35 | 61.22 | 60.75 | 5.49 | 7.72 | 102.28 | 85.11 |
| `opening_visit` | 8.06 | 26.26 | 10.79 | 59.79 | 61.55 | 4.66 | 8.58 | 104.38 | 84.90 |
| `opening_view` | 7.84 | 27.98 | 8.12 | 61.71 | 57.55 | 4.66 | 12.57 | 151.01 | 93.73 |
| `body_visit` | 8.15 | 28.48 | 10.19 | 59.14 | 58.07 | 5.16 | 8.82 | 116.27 | 88.28 |

## 6. Engineering Verdict & Recommendation

### Ranked Candidate Summary (vs. `baseline`)

1. **`opening_view`** (Local): SR 25.00% (+2.60 pp), SPL 9.59% (+0.53 pp), net +13 episodes (+39/-26), VLM calls +10.64/ep, clustering -33.226 ms/step — _not statistically significant at α=0.05_.
2. **`cognav_cc`** (Published): SR 24.00% (+1.60 pp), SPL 9.83% (+0.77 pp), net +8 episodes (+31/-23), VLM calls +2.07/ep, clustering -33.707 ms/step — _not statistically significant at α=0.05_.
3. **`vlfm_contour`** (Published): SR 24.00% (+1.60 pp), SPL 8.72% (-0.34 pp), net +8 episodes (+33/-25), VLM calls +40.21/ep, clustering -33.986 ms/step — _not statistically significant at α=0.05_.
4. **`opening_visit`** (Local): SR 23.80% (+1.40 pp), SPL 9.52% (+0.45 pp), net +7 episodes (+32/-25), VLM calls -2.27/ep, clustering -32.415 ms/step — _not statistically significant at α=0.05_.
5. **`apexnav_pca`** (Published): SR 23.00% (+0.60 pp), SPL 9.53% (+0.47 pp), net +3 episodes (+33/-30), VLM calls +48.52/ep, clustering -35.857 ms/step — _not statistically significant at α=0.05_.
6. **`strive_dbscan`** (Published): SR 22.60% (+0.20 pp), SPL 8.86% (-0.21 pp), net +1 episodes (+28/-27), VLM calls -4.00/ep, clustering -33.847 ms/step — _not statistically significant at α=0.05_.
7. **`body_visit`** (Local): SR 22.60% (+0.20 pp), SPL 8.69% (-0.37 pp), net +1 episodes (+31/-30), VLM calls -0.84/ep, clustering -31.245 ms/step — _not statistically significant at α=0.05_.

### Concrete Recommendation

- **Keep `baseline` as default for now; `opening_view` shows a positive directional signal** (Δ SR = +2.60 pp, Δ SPL = +0.53 pp), but the difference did not reach α=0.05 significance on 500 paired episodes (McNemar p=0.1360). Inspect the regressed episodes above before deciding whether to iterate on `opening_view` or expand to the full 2,195-episode split.
