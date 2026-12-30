# Hard-64 route commitment: as-run results (one candidate agent error)

Ideal (GT) visible-instance detector and target masks; anchor score-once; qwen2.5vl:3b on GPU; seed 17. Both arms have all 64 identical ordered starts and targets. Configurations match except for the source fingerprint. No episode was dropped or rerun.

| Arm | Success rate | Mean SPL | Mean steps | VLM calls | Mid-route RPT* replans | No-target steps | Agent errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Before `5f4ffa3d` | 28/64 (43.75%) | 0.2057 | 335.84 | 4,615 | 719 | 1,377 | 0 |
| After `f8535f2b` | 24/64 (37.50%) | 0.1673 | 342.34 | 2,647 | 84 | 891 | 1 |
| After minus Before | -6.25 pp | -0.0384 | +6.50 | -1,968 | -635 | -486 | +1 |

Paired successes: 3 gained and 7 lost. VLM call failures: 0 in both arms. Counts are totals; steps and SPL are per-episode means.

The strict error-free publisher withheld `comparison.md`. The benchmark itself records an agent exception as a forced STOP and a failure. The table above includes that episode as recorded.
- After `2azQ1b91cZZ/000131`: `ValueError: Observed map exhausted; increase method map_size_m` during target closing; 314 actions including the forced STOP, SR=0, SPL=0.

Sensitivity only, omitting that pair from **both** arms (n=63): Before 27/63 successes, mean SPL 0.2012; After 24/63 successes, mean SPL 0.1700. This is not the primary 64-start result.

[Per-episode measurements](episodes.csv) contain one row per matched start, including each arm's termination reason.
