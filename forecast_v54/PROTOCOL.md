# V5.4 comparison plan

This plan precedes scoring either new candidate. The Ridgecrest pilot, V5.3
detection results and previous benchmark scores informed the hypotheses. The
two experiments have different information and forecasting horizons. Never
combine their gains. No replacement of the reference model on this evidence.

## A. Direct comparison on all seven EarthquakeNPP tasks

Use the V5.2 [protocol](../forecast_v52/PROTOCOL.md), 33 checksummed inputs,
corrected reporting cells, training windows, control draws, hyperparameters,
normalization and integration. Refit the regional and adaptive ETAS baselines
and reproduce V5.2 in each paired comparison. Origin times imply immediate
updates in the historical catalog. There are no historical release versions
or reliability labels in these inputs. Do not import measured California
revision distributions, waveforms or parameters trained on later releases.

Add two sets of six columns to the V5.2 geometry arm. Use the most recent
96 strictly earlier reports. See [features.py](features.py) for exact formulas.

* Spatial sensitivity uses Gaussian smoothing with extra standard deviations
  of 0.25, 1.5 and 5 km and weights 0.6, 0.3 and 0.1. Measure the contrasts
  between scales, mixture intensity, concentration, offset and age.
* Visibility sensitivity uses a decaying local threshold after a large shock,
  clipped to 0–1.5 units above the task cutoff. Compute gaps, support and
  deficits under an illustrative Gutenberg–Richter slope of 1 and productivity
  slope of 0.8. Retain reports that contradict the assumed threshold.

Fit separate spatial, visibility and joint additions. The primary V5.4 forecast
is the equal **intensity** average of geometry, recovery, context and the three
new arms. No task-specific adjustments. Compare with V5.2, V3 and adaptive ETAS.
Report the three new arms against geometry to check whether any improvement
goes beyond averaging. Report log likelihood gains per event, Monte Carlo
standard errors, paired 30 and 180 day block intervals (2,000 draws, seed 1).
Summarize wins and the median without pooling overlapping tasks. The original
target remains 1.5× adaptive and above V3 on every task. An across-task advance
over V5.2 requires positive paired scores on all seven. Label marginal effects
as uncertain if intervals include one or integration error is comparable.

## B. Forecasting with actual historical releases

Use SCEDC local earthquakes, one snapshot strictly before each fixed UTC issue
and at most 36 hours old. Git timestamps proxy for availability. They do not
establish exact dissemination times. Schedule issues at midnight on the 6th
and 20th of February through December. Omit 2018-11-06 for a stale snapshot.
Fit on 2018 and 2020–22 (87 issues). Evaluate on 2023–25 (66 issues). Exclude
2019, including the exploratory Ridgecrest sequence. Reference each origin
year to its last archive release before February 1 of the following year.
Every calibration release must precede the first evaluation date. Label
maturity varies. Use the 2017 catalog for a fixed spatial background.

Use only the previous 30 days with origins strictly before the selected
commit. Match releases by event ID in the same history window before magnitude
or box cuts. Fit revisions and missing-report sensitivity on the training
pairs. Repeated appearances count once per issue. Backfill includes ID and
classification changes. Missing reports in both versions are unidentifiable.

* Fit the unchanged, small (≤1 km) and large revision mixture in
  [response.py](response.py), clipping radii at 15 km, shrinking frequencies
  and second moments by 50 parent observations through age, quality, phase
  count and magnitude. Add component variances to spatial kernel variances.
* Fit an upward-only multiplier in [delay.py](delay.py) from later-only
  versus reported triggering mass, stratified by age, magnitude, nearby
  activity and recent large earthquakes. Pool toward one, cap at two and
  leave unsupported groups unchanged. No synthetic events are inserted.

The primary target is M≥3 on the **first UTC day**. Also report M≥2.5 and
the full seven-day horizon at both thresholds. Freeze each forecast at issue
without updates. Use daily Poisson scores with quiet periods and 0.001°
reported cells centered in [32, 37) latitude and [−122, −114) longitude.
Use an ETAS-style direct triggering approximation with a Gaussian spatial
kernel and a fixed background. The backend differs from benchmark A.
Sources start at M1.5. Use the productivity and one-day power-law integrals
in delay.py, aging the same reports for subsequent days. Mix a 2017 M≥2
background smoothed at 4 and 25 km (70/30) with 5% uniform. Tune the base
trigger width over 0.5, 1.5, 4 km using training scores only. Include
0.01 × 10^(M−2) km² source variance. Normalize each kernel over the box.
Fit nonnegative background and triggering coefficients per model, threshold
and horizon by training likelihood at the same selected width.

Compare the combined model against unmodified history, fixed 1 km additional
blur, learned revisions alone and backfill alone. Report location and count
components separately. Group issues by calendar month, pair whole months in
2,000 bootstrap draws (seed 54) and omit the busiest month as a sensitivity
test. These intervals do not imply that adjacent months are independent.
Require positive full score against the unmodified and fixed-blur models
with and without the busiest month before advocating further validation.
Do not change model selection if an auxiliary threshold or horizon does better.

### Implementation details fixed before the release comparison

Use a common Cartesian approximation at 34.5° N and a 6,371 km Earth radius.
After fitting revision and delay corrections on the full local histories,
keep in-box parents. Use the same issue-time factors and blur for all seven
days. Increase each parent's age by the forecast day index for the triggering
integral. Widths combine by addition of variances. Use one pair of coefficients
shared across all days within each horizon, fitted separately by arm, horizon
and threshold. Match the total training count, then maximize the training
log likelihood over the fraction assigned to triggers (0 to 1−1e−8) to
retain some background. Pick the base width separately per horizon and
threshold, preferring the smaller value for equal maxima. Apply that width
to all arms. The correction model and coefficient fit share training data.
All evaluation inputs to the forecast must come from older releases.

For A, each earlier report's visibility gap uses its own 96 strictly
earlier neighbors in time, making the nested history longer than 96.
