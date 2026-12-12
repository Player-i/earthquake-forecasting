# Pre-registration: does GPS slow slip add forecast power beyond strong ETAS?

Written 2026-12-11 06:21 UTC, after the slow-slip detector ran and before any comparison of its detections with earthquakes. Every rule below is fixed; the results will be reported whatever they show.

## Question
Do slow-slip episodes detected in daily GPS raise the rate of earthquakes near them in the following four weeks, beyond what the study's strong ETAS model already forecasts?

## Fixed inputs
- Detector: `slowslip/detector.py`, sha256 `b554002bd8cc098d7af9ad70e95a2b2638435355b6911c839e4eb77f6b3d15ff`. Causal (each ramp ends on its detection day; past data only). Checked only against Cascadia tremor, never against earthquakes: 35 of 45 major tremor episodes found, 3 false alarms in 60 detections; with random date shifts 11.6 and 18.5 (p < 0.001 for both).
- Detections: `.cache/global/slowslip/detections.csv`, sha256 `82a6228f43421a33f3fce881002a825d526140ca01390854b892f4b71aa14091`: 413 detections, 2010-01-01 to 2026-11-14, from 3283 NGL stations and 1660 Slab2 interface sources (20, 35, 50 km depth).
- Test code: `slowslip/forecast_test.py`, sha256 `536d7b4ea7449bdbb183cb26b4e730c049f734cada3a5b67c87c6f2a89016fcb`.
- Forecast: the study's strong ETAS (fits `FITS/parameters_*_freebg_full.json`, fitted on 2000 to 2019) and its weekly engine (`etasfast/bench/score_fast.py`), weeks of 7 days from 2010-01-01.
- Earthquakes: the study's zone catalogues (ComCat, magnitudes rounded to 0.1). Zone completeness magnitudes range 4.7 to 4.9.

## Combined forecast
1. Each detection (day d, source j) raises an alarm in the disk of 150 km around the source, over the weekly periods that start in (d, d + 28 days].
2. A detection within 300 km of an alarm still running on its next day extends that alarm to d + 28 instead of opening a new one, so alarms running in the same week never overlap.
3. Inside alarms the forecast is strong ETAS times a gain G; outside, strong ETAS unchanged.
4. Expected counts inside an alarm cell (disk, week, zone) come from strong ETAS: background plus the triggered rate of every earlier quake, each kernel's share inside the disk and the zone from 256 equal-mass points, times the week's cascade factor and the Gutenberg-Richter share above the target magnitude.
5. G = (N + 1) / (E + 1) from the alarm cells in weeks starting before 2020-01-01 (training), with N the observed and E the expected target quakes.

## Primary test
- Targets: zone quakes of magnitude 5.5 or more (no zone has completeness above 4.9).
- Test period: weeks starting 2020-01-01 to 2026-12-04, using only alarms from detections made by 2026-11-14.
- Statistic: log-likelihood gain of the combined forecast over strong ETAS in the test period, dLL = N_test ln G - (G - 1) E_test.
- p-value: 1,000 cyclic shifts of all detection dates by one random offset between 60 days and the span minus 60 days; alarms rebuilt and G refitted on the training weeks for each; p = (1 + number of shifts with dLL at least the observed) / 1001.
- Success: p < 0.05 with G > 1.

## Secondary (reported whatever they show)
- Magnitude 6.0 and 7.0 targets, same procedure.
- Only detections not within 60 days after a magnitude 6 or larger quake within 300 km (removes afterslip).
- The gain inside alarms in the test period alone (N / E, 95% Poisson interval), and per Slab2 region (descriptive).
- Information gain per quake: exp(dLL / number of test-period targets within 150 km of a detector source).
