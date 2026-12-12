# v3's method on the EarthquakeNPP benchmark

EarthquakeNPP ([Stockman, Lawson and Werner 2026](https://arxiv.org/abs/2410.08226), TMLR) scores forecasts of every quake
above the magnitude cutoff on 7 California catalogs, with fixed train, validation and test windows. In the published results
the benchmark's ETAS beats all five neural point processes tested. We put v3's learned correction on top of the benchmark's
own fitted ETAS, made every choice on the validation windows, and scored each test window once with the benchmark's metric.
We then built two stronger ETAS baselines, had the pipeline audited independently, ran a null test and re-scored everything
from checksum-locked code.

## Result

Test log-likelihood per quake (temporal plus spatial; higher is better). Gains are v3 minus each ETAS, integrated over the
benchmark region, with 95% intervals from a 30-day block bootstrap (2,000 resamples). The strongest ETAS is ETAS refit with
an adaptive background map (below); it is the best ETAS on every catalog.

| Catalog | Test quakes | Benchmark ETAS | Strongest ETAS | v3 | Gain over benchmark ETAS | Gain over strongest ETAS |
|---|---|---|---|---|---|---|
| ComCat, Mc 2.5 | 21,889 | -7.255 | -7.124 | -6.948 | +0.306 (0.270 to 0.344) | +0.176 (0.145 to 0.210) |
| SCEDC, Mc 2.0 | 13,062 | -4.993 | -4.901 | -4.397 | +0.596 (0.556 to 0.617) | +0.504 (0.423 to 0.542) |
| SCEDC, Mc 2.5 | 5,464 | -5.399 | -5.278 | -4.978 | +0.419 (0.370 to 0.538) | +0.299 (0.278 to 0.353) |
| SCEDC, Mc 3.0 | 2,063 | -5.780 | -5.605 | -5.498 | +0.282 (0.203 to 0.494) | +0.107 (0.075 to 0.189) |
| White, Mc 0.6 | 24,080 | -2.240 | -2.135 | -1.981 | +0.254 (0.235 to 0.277) | +0.155 (0.127 to 0.181) |
| QTM San Jacinto, Mc 1.0 | 4,399 | -4.266 | -4.088 | -3.930 | +0.330 (0.289 to 0.376) | +0.158 (0.095 to 0.234) |
| QTM Salton Sea, Mc 1.0 | 4,103 | 0.017 | 0.129 | 0.430 | +0.403 (0.359 to 0.450) | +0.300 (0.247 to 0.348) |

v3 beats the benchmark's ETAS on all 7 catalogs by 0.25 to 0.60 per quake (1.29x to 1.81x), and the strongest ETAS we could
build by 0.11 to 0.50 per quake (1.11x to 1.66x), with every interval above zero.

![v3's gain over three ETAS versions on the 7 catalogs](npp_gains.png)

Figure. v3's gain in log-likelihood per test quake over three ETAS versions: the benchmark's fitted ETAS (uniform
background), ETAS with a fixed-width background map, and ETAS with an adaptive background map. Bars are 95% intervals
(30-day block bootstrap, 2,000 resamples). Grey circles are the same frozen recipe run on catalogs simulated from each
fitted ETAS (15 runs), where the true gain is zero. Test quakes per catalog: 2,063 to 24,080.

## Stronger ETAS baselines

- **Fixed-width map.** ETAS refit with a Gaussian-smoothed background map whose weights come from the fit. The map width
  was chosen on validation (5 km on ComCat and SCEDC; 0.5 km, the end of the grid, on White, San Jacinto and Salton Sea).
  It gains -0.001 to +0.142 per quake over the benchmark ETAS. v3 beats it by 0.16 to 0.56.
- **Adaptive map.** Each quake's kernel width is the distance to its k-th nearest neighbour, with a floor, after
  [Helmstetter et al. 2007](https://doi.org/10.1785/gssrl.78.1.78). k (2 to 20) and the floor (0.05 to 0.5 km) were chosen on
  validation. It gains +0.09 to +0.18 over the benchmark ETAS and beats the fixed-width map on all 7. v3 beats it by 0.11 to
  0.50.

The best background map accounts for 15% to 62% of v3's margin over the benchmark ETAS. It is
more than half only on SCEDC Mc 3.0 and San Jacinto.

## How it was checked

- **Reproduction.** Our scorer reproduces the benchmark's published ETAS scores on all 7 catalogs to 5 decimals.
- **Independent audit.** A separate agent re-read the pipeline from scratch and found no leak or scoring error that moves
  any total by 0.01 per quake or more:
  - every feature uses only earlier quakes, and the scored quake's own magnitude is never used;
  - every choice was made on validation, and each test window was scored once;
  - an independent loader gives the same test quakes, region, cutoffs and windows;
  - 4x more control points move the totals by about 0.001;
  - there is at most one exact duplicate per catalog;
  - v3 is ahead of the benchmark ETAS in 90% to 100% of 30-day blocks, and dropping each catalog's 3 best blocks still
    leaves +0.25 to +0.58.
- **Null test.** On catalogs simulated from each fitted ETAS (ETAS refit on the simulated data, frozen recipe run end to
  end, test scored once; 15 runs), v3 gains 0.000 to 0.010 per quake, against 0.25 to 0.60 on the real catalogs. It never
  beats the true model that generated the data (v3 minus truth: -0.003 to -0.023).
- **Locked code.** Checksums of every file the pipeline uses are in npp_frozen_hashes.txt. All 7 catalogs were re-scored
  from the locked code: every total matches to 1e-11, with the same validation choices.
- **Monte Carlo error** of the totals: 0.004 to 0.014 per quake.

## Where v3's edge over the strongest ETAS comes from

- **Both timing and location.** The temporal part improves by 0.025 to 0.174 per quake, the spatial part by 0.082 to
  0.397.
- **Not mainly missing small quakes after big ones.**
  - Quakes within a day of a nearby large quake (2 magnitude units above the cutoff, within 20 km) carry 21% to 40% of the
    edge while being 10% to 38% of the quakes, so 60% to 79% of the edge lies outside that first day. The edge is most
    concentrated there on San Jacinto and White.
  - On 5 of 7 catalogs, most of the edge comes from quakes more than a week from any such quake.
  - Within the first day, real counts are 1.4 to 2.2 times what the strongest ETAS expects, and v3 raises its rates. Missed
    detections would push the other way.
- **What the trees use most** (permutation importance on validation):
  - the share of ETAS's rate at that point that is background;
  - ETAS's own rate;
  - the count of nearby quakes in the last 30 days;
  - the 10-year rate within 1 to 2 km;
  - location.

  In words: v3 adjusts ETAS most according to how much of ETAS's rate at a spot is background, and how active that spot
  has been over the last month and, at the 1 to 2 km scale, over the last 10 years. The ranking shows what v3 uses, not in
  which direction.

## What was set on validation only

- Feature scales (1 to 10 km radii, 1-hour and 6-hour windows for small California quakes) were fixed before looking at
  validation; validation confirmed them on all 7 catalogs (+0.04 to +0.08 per quake).
- Location features won on validation in all 7. Tree size: largest tried on ComCat and SCEDC Mc 2.0 and 2.5, medium
  elsewhere. The smoothed map got zero weight everywhere.

## Related work

- In the benchmark paper, none of the five neural point processes beat ETAS
  ([Stockman, Lawson and Werner 2026](https://arxiv.org/abs/2410.08226)).
- Later 2026 papers report partial results:
  - neural renewal-process models comparable to ETAS ([Zhan et al. 2026](https://doi.org/10.1029/2025EF007342) (not read
    in full));
  - DeepSTPP below ETAS overall, ahead only on timing at low cutoffs
    ([Tian et al. 2026](https://doi.org/10.1029/2025EF007318) (not read in full));
  - a diffusion model slightly ahead of tuned ETAS on San Jacinto and Salton Sea, in a different, horizon-based score
    ([Zhu 2026](https://arxiv.org/abs/2607.24109)).

  We found no earlier report of a method beating ETAS on the benchmark's own score on all 7 catalogs.

## Limits

- **No test on future data yet.** All results are on the benchmark's fixed test windows.
- **ETAS variants not tried:**
  - fault-shaped (anisotropic) aftershock zones;
  - ETAS that models short-term incompleteness, which could take part of the first-day share;
  - ETAS with spatially varying parameters.
- **The adaptive map's grid.** Its floor sat at the top of the grid (0.5 km) on three catalogs, where the last step gained
  0.005 to 0.019 on validation. That is small next to v3's smallest margin (0.107).
- **Calibration.** Part of the temporal gain is getting total counts right: over the test windows the strongest ETAS misses
  the observed total by up to 18%, v3 by up to 12%.
- **Feature importance** uses one shuffle on the train-only model, and correlated features share credit.
- **Rebuilding on the stronger base is weaker.** v3's correction rebuilt on the fixed-width-map ETAS scores 0.01 to 0.09
  below frozen v3, likely because the map is built from the same training quakes the correction learns from. The headline
  uses frozen v3, which never saw the stronger baselines.
- **What the null test does not cover.** It simulates uniform-background ETAS, with catalogs 0.5 to 0.79x real size, one
  replicate on the three large catalogs, and refits with our ETAS code rather than the ETH package. It rules out leaks and
  scoring bugs. It does not show that a still stronger ETAS could not close the gap.
- **Integration domain.** The benchmark's code integrates aftershock rates over the whole plane, while its definition uses
  the region; we used the region. This changes the gains by under 0.01.
- **Neural scores** are the published ones, not reruns.

Code: forecast_v4/npp/. Checksums of the code as it was run are in npp_frozen_hashes.txt and
earthquakenpp/round3_new_code_hashes.txt; the published scripts differ only in machine-specific paths
(tools/verify_hashes.py lists which). Results: results/earthquakenpp/ (summary.csv, summary_freebg.csv,
summary_adaptive.csv, results_frozen_<catalog>.csv, gain_breakdown.csv). Audit and null test: audit/.
