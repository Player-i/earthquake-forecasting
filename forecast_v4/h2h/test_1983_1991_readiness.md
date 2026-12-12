# Test period 1983-01-01 to 1992-01-01: readiness (no forecast scored)

Written by forecast_v4/h2h/readiness_1983.py. Catalog: ComCat M4.0+ zone catalogs from 1973 (`zone_m40.pkl`, depth <= 70 km, inside each of the 57 zones). Only counts, magnitudes and feature tables are computed here; no model is fitted, applied or scored on 1983-1991.

## Summary

- **Targets:** 669 M6+ in 51 zones and 68 M7+, in 37 blocks of 13 weeks (the last is 11 days). 92% of the M6+ carry a moment magnitude in ComCat, so the target list is as complete and as consistent as in 2000-2019.
- **Rates:** per year, 1983-1991 has x0.82 the M6+ rate of 2000-2019, x0.68 the M>=mc rate and x0.24 the M4.0-to-mc rate.
- **Completeness is about 0.3 units worse than the zones' mc assumes:** the most populated 0.1 bin of M4.0+ has median 4.7 (2000-2019: 4.4) and the b-value above mc has median 1.00 (2000-2019: 1.10). 32 of 57 zones are flagged; 4 have very poor coverage, holding 4 of the 669 M6+ targets. 78% of the quakes between mc and M6 are mb.
- **Consequences for the test:** every catalog-driven model is fed fewer parents near mc than in its 2000-2019 fit, so triggered rates and expected counts run low for all of them alike; the level-matched score removes the level. The M4.0-to-mc triggers of S are about a quarter of their 2000-2019 rate, so S will sit close to B. Learned corrections trained on 2000-2019 see shifted count features (largest for M4.0+ counts).
- **Builds:** final.full_model (parents from 1973) and learned.rows_for_zone build for 1983-1991 in the three zones tried (NA/PA#0, OK/NA#0, AU\PA#0): every feature of the frozen 1-hour G is present, target counts match the catalog, and the 10-year windows are full from 1983-01-01 (featc.c caps every lookback at 3650 days; the catalog starts 1973-01-01). Parents before 1973 are absent for every model alike.
- **Harness:** run_h2h refuses the period unless allow_test=True (checked).

## Targets and blocks

- Period [-2557, 730) days since 1990-01-01: 37 blocks of 13 weeks; the last block is 11 days (block_bounds rule).
- Targets: **669 M6+** (magnitude >= 5.95) in 51 zones, **68 M7+**; quakes at or above completeness: 13581. The harness's shared target list has 669 rows.
- Quakes counted in two zones (overlapping polygons): 0 M6+ ids appear in more than one zone; each zone scores its own copy, as in v3.
- The harness guard refuses this period unless allow_test=True: True.

## Rates against 2000-2019 (all 57 zones, per year)

| Period | M>=mc | M6+ | M7+ | M4.0 to mc | M>=mc per M6+ |
|---|---|---|---|---|---|
| 1973-1982 | 1251 | 54.6 | 7.70 | 750 | 22.9 |
| 1983-1991 | 1509 | 74.3 | 7.56 | 1140 | 20.3 |
| 1992-1999 | 1433 | 87.9 | 8.12 | 2608 | 16.3 |
| 2000-2019 | 2206 | 90.7 | 8.95 | 4704 | 24.3 |

- 1983-1991 against 2000-2019: M>=mc rate x0.68, M6+ x0.82, M4.0 to mc x0.24.
- Per year 1983-1991 (all zones): M>=mc 1425, 1321, 1727, 1769, 1494, 1317, 1439, 1630, 1459; M6+ 74, 43, 95, 78, 103, 62, 62, 73, 79; M4.0 to mc 834, 781, 1131, 1326, 1357, 1138, 1082, 1343, 1270.
- Zone medians of the rate ratio (1983-1991 / 2000-2019): M>=mc 0.76, M6+ 0.74, M4.0 to mc 0.20.
- b-value above mc (Aki-Utsu, zones with >= 25 quakes): median 1.00 in 1983-1991 against 1.10 in 2000-2019 (study's b: median 1.09). Most populated 0.1 bin of M4.0+: median 4.7 in 1983-1991 against 4.4 in 2000-2019; zone mc is 4.7 to 4.9.

## Coverage flags

**Very poor coverage (tier 1, 4 zones, 4 of 669 M6+ targets):** median annual count of M>=mc quakes below 0.4 of 2000-2019's, or 3+ of 9 years without one where 2000-2019 had 3 or more per year. Low ratios can also come from 2000-2019's giant sequences; the median damps that.

| Zone | mc | M6+ 83-91 | M>=mc 83-91 | median-annual ratio | mean-rate ratio M>=mc / M6+ / M4.0-mc | peak bin 83-91 / 00-19 | b 83-91 / 00-19 | notes |
|---|---|---|---|---|---|---|---|---|
| AU\PA#0 | 4.7 | 1 | 5 | 0.00 | 0.18 / 0.74 / 0.01 |  / 4.0 |  / 1.24 | median annual M>=mc count x0.00 of 2000-2019; 5 of 9 years without an M>=mc quake (2000-2019: 3/yr); 6 M>=mc quakes in 1973-1982 |
| IN\BU#0 | 4.7 | 3 | 61 | 0.27 | 0.11 / 0.26 / 0.07 | 4.5 / 4.5 | 1.21 / 1.19 | median annual M>=mc count x0.27 of 2000-2019 |
| AN\SA#0 | 4.7 | 0 | 12 | 0.33 | 0.44 / 0.00 / 0.00 |  / 4.4 |  / 0.94 | median annual M>=mc count x0.33 of 2000-2019; 4 of 9 years without an M>=mc quake (2000-2019: 3/yr) |
| PA/SS#0 | 4.7 | 0 | 8 | 0.33 | 0.12 / 0.00 / 0.08 |  / 4.5 |  / 1.10 | median annual M>=mc count x0.33 of 2000-2019; 3 of 9 years without an M>=mc quake (2000-2019: 7/yr) |

**Incomplete at the zone's mc (tier 2, 28 zones, 493 M6+ targets):** most populated 0.1 bin of M4.0+ above mc, or b-value more than 2 SE below 2000-2019: NH/AU#0 (46), SU/AU#0 (19), BU/IN#0 (1), KE/PA#0 (46), PA/WL#0 (2), MS/SU#1 (2), MS\BH#0.1 (5), BS/SU#0 (4), SB/SS#0 (35), PA/AU#0 (33), PA/AU#1 (5), PA\OK#0 (21), TO/PA#0 (38), BH/CL#0 (3), PS/PA#1 (3), NZ\SA#0 (40), CL\WL#0 (7), SW/SA#0 (21), BH\BS#0 (9), SS\WL#0 (6), MS\BH#0 (4), PS\SU#0 (34), NB\WL#0 (13), NB/SS#0 (8), BH/SU#0 (14), NA/PA#0 (58), MS/SU#0 (15), SL/AN#0 (1).

Zones with fewer than 10 M>=mc quakes in 1973-1982 (thin history and past-only map for a 1983 forecast): AU\PA#0 (6).

Per-zone numbers for all 57 zones: readiness_zones.csv; per zone and year: readiness_counts_zone_year.csv.

## Magnitude types (share of quakes, from the raw ComCat files)

magType is missing for 0.0% of 1983-1991 zone quakes.

| magType | 1983-1991 mc to 5.95 (n=12912) | 1983-1991 M6+ (n=669) | 2000-2019 mc to 5.95 (n=42311) | 2000-2019 M6+ (n=1815) |
|---|---|---|---|---|
| mb | 0.784 | 0.013 | 0.685 | 0.039 |
| mw | 0.174 | 0.903 | 0.003 | 0.006 |
| ms | 0.039 | 0.060 | 0.002 | 0.002 |
| mwb | 0.000 | 0.019 | 0.026 | 0.156 |
| mwc | 0.000 | 0.000 | 0.202 | 0.405 |
| mwr | 0.000 | 0.000 | 0.018 | 0.001 |
| mww | 0.000 | 0.000 | 0.058 | 0.390 |

## Parents and features build for 1983-1991 (three zones, nothing fitted or scored)

final.full_model (2000-2019 fits, parents from 1973) and learned.rows_for_zone at the 1-hour delay with the frozen S settings (s=0.3133, kappa=0.8014), controls r=4.8, seed 13000 + zone index. Zones: the one with most M6+ targets, the median one, and the worst flagged zone with targets.

| Zone | rows | M5+ targets (catalog) | M6+ targets (catalog) | controls | parents before 1983 | M4.0-mc parents before 1983 | features missing vs G_1h | all-NaN features | largest NaN-share rise (feature) |
|---|---|---|---|---|---|---|---|---|---|
| NA/PA#0 | 5064 | 549 (549) | 58 (58) | 4515 | 790 | 749 | 0 | 0 | +0.03 (slab_dip) |
| OK/NA#0 | 499 | 61 (61) | 6 (6) | 438 | 46 | 36 | 0 | 0 | +0.00 (mean_exc_r150) |
| AU\PA#0 | 72 | 4 (4) | 1 (1) | 68 | 6 | 2 | 0 | 0 | +0.75 (mean_exc_r150) |

Largest feature shifts at the controls, 1983-1991 against the same zones' 2000-2019 training controls (standardized mean difference, mean over the three zones):

| Feature | NA/PA#0 | OK/NA#0 | AU\PA#0 | mean abs |
|---|---|---|---|---|
| m40_log1p_n_r200_t3650 | -0.39 | -0.82 | -5.25 | 2.15 |
| mean_dep_r75 | 0.61 | 0.56 | 4.69 | 1.95 |
| mean_exc_r150 | 0.65 | 1.21 | 3.80 | 1.89 |
| log1p_n_r200_t3650 | 0.09 | -0.19 | -4.20 | 1.49 |
| m40_log1p_n_r75_t3650 | -0.23 | -0.43 | -3.63 | 1.43 |
| log1p_n_r75_t3650 | 0.11 | -0.05 | -2.79 | 0.98 |
| m40_log1p_n_r200_t365 | -0.06 | -0.28 | -2.09 | 0.81 |
| log1p_global_m7_t365 | -0.47 | -0.82 | -0.77 | 0.69 |
| m40_log1p_n_r25_t3650 | -0.18 | -0.29 | -1.38 | 0.62 |
| log1p_n_r200_t365 | 0.43 | 0.10 | -1.18 | 0.57 |

## Running the final test (one call)

```python
PERIOD = "test_1983_1991"; DELAY = 1 / 24; ALLOW_TEST = True; TAG = "final"
EXTRA_MODELS = [...]   # objects with name, log_rate(z, t, la, lo, delay), expected(z, edges, delay) -> E or (E, V), optional prepare(T1, T2, delay, zones, targets)
EXTRA_INPUTS = [...]   # or paths written by h2h.save_inputs(h2h.build_inputs([model], T1, T2, DELAY, A, ZN, BETA, MC, allow_test=True), path)
exec(open("forecast_v4/h2h/run_test.py").read())
```

- run_test.py builds forecast v3's B, S, S x G and final blend for the period (h2h.v3_models: 2000-2019 fits, parents from 1973, frozen G of the delay, controls seed 13000 + zone index, S x G expected count by the control-variate estimator with its Monte Carlo variance; the blend's map and basic ETAS use 1973 to the period start), adds the other models, and writes h2h_final_test_1983_1991_1h.csv (every ordered pair; raw and level-matched; M6+ and M7+) and the merged inputs. The same call on PERIOD = "dev_2010_2019" (in-sample for the 2000-2019 fits, so a pipeline check only) took 169 s, 153 s of it building the S x G rows.
- Units every model must use: ln rate density (per day per km^2) of quakes at or above the zone's mc at each of the 669 targets, and expected counts of M >= mc quakes per 13-week block and zone; the harness applies Pt = exp(-BETA (Mt - ZMC)). A non-finite log rate stops the build. A model that predicts M6+ directly must divide by Pt6.
- Targets come from zone_m40.pkl (magnitude >= 5.95, depth <= 70 km, inside the zone), so models must take their parents from the same catalog and use only quakes with t < target time - delay.

