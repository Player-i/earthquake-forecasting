# Step 3: AI correction to strong ETAS from the earthquake record (pre-registration)

Written 2026-12-11, before any model output is compared with a 2020-2026 earthquake.

## Question

Can a machine-learned model that sees only the earthquake catalog beat strong ETAS on 2020-2026, years no model was fitted on? Strong ETAS (fitted on 2000-2019, frozen) is the bar: it beats a plain map of past quakes by 2.07x per M6+ quake and 1.45x per M7+ quake on 2020-2026 (`strong_etas_report.md`).

## Model

- Forecast = strong ETAS x G, where log G = alpha * f(features) and f is a gradient-boosted tree ensemble (scikit-learn 1.9.1 `HistGradientBoostingRegressor`, Poisson loss: target N/E, weight E, which is the Poisson likelihood of N with offset log E).
- Cells: 1-degree squares in each zone's own frame (shifted longitudes), clipped to the zone polygon; the same 883 weekly forecasts from 2010-01-01. Strong ETAS expected counts per cell and week from the study's fitted values: direct aftershocks integrated over each cell with 16 x 16 quadrature points per kernel, background kernels the same way, times the study's cascade factor for later generations. Check: summed over a zone's cells, they must match the zone totals (within 2%).
- Inside a cell the forecast keeps strong ETAS's shape, so the score change is exactly sum over targets of log G minus the sum of (G - 1) E.

## Features (each from quakes before the week began, or from strong ETAS's own earlier forecasts)

Counts use M4.95+ (above completeness, M4.7-4.9, in every zone). Block = the 3 x 3 cells around the cell.
1. log10 of the strong-ETAS expected M5.0+ count for the cell-week; share of it that is background.
2. log(1 + count) in the cell over the past 1, 4, 13, 52, 260 and 520 weeks; in the block over 4, 52 and 520 weeks.
3. log((count + 1) / (strong-ETAS expected count + 1)) over the past 4, 52 and 260 weeks, in the cell and in the block: where the model has been running hot or cold.
4. Largest magnitude in the block over the past 1, 4 and 52 weeks; log10 days since the last M6+ in the block (capped at 20 years).
5. Mean depth of M4.95+ quakes in the block since 1990; share of M5.5+ among M4.95+ in the block over 520 weeks (a b-value proxy).
6. log(1 + count of M4.95+ in the whole zone in the past week).

No zone identity, coordinates or dates are features.

## Training and selection (2010-2019 only)

- Rows: cell-weeks with a positive expected count. Targets M5.0+. All rows with a quake, plus a random 10% of the others weighted 10x (seed 0).
- Selection: fit on 2010-2016, score on 2017-2019 (all rows, no sampling) by the M5.5+ log-likelihood gain over strong ETAS. Grid: learning rate 0.05; max leaf nodes 7, 15, 31; minimum leaf size 200, 1,000; L2 penalty 0, 1; number of trees up to 600, chosen by the validation score every 25 trees. Then alpha in {0.25, 0.5, 0.75, 1} on the same validation score.
- Final model: refit on all 2010-2019 rows with the chosen settings, tree count and alpha. Frozen before the test.

## Test (2020-2026, run once)

- Primary: M6+ quakes (511), information gain per quake over strong ETAS = exp(score / 511), with a 95% interval from 2,000 block-bootstrap resamples of the weeks (13-week blocks).
- Success: gain above 1 with the 95% interval above 1.
- Secondary: M5.5+ and M7+ (57) the same way; number of zones where the model wins; gain over the plain map (strong ETAS's 2.07x times the model's gain).
