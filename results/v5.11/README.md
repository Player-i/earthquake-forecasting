# V5.11 · The count correction lost on delayed weekly histories

The [frozen test](../../forecast_v511/PROTOCOL.md) failed its survival criterion.
Across 38 seven-day Southern California M≥3 issues in February–October 2026
there were 107 reports and six quiet weeks. V5.10 expected 77.61 reports.
Its count correction reduced integrated log likelihood by 3.496 nats
relative to scaling the identical intensity by 0.95. Both calibration
streams lost to each of the two count controls.

| Comparison for V5.10 | Control expected | Gain per report | Paired 95% interval | Second stream gain |
|---|---:|---:|---:|---:|
| Fixed 0.95 | 90.00 | 0.9679 | 0.9357–1.0233 | 0.9615 |
| Unscaled | 94.74 | 0.9611 | 0.9173–1.0380 | 0.9548 |
| Best of eight ETAS, refitted adaptive | 95.99 | 0.7377 | 0.5655–1.0508 | 0.7329 |

Gain is exp(total paired log likelihood difference / reports). The fixed
0.95 comparison holds the time and location predictions constant. Its
assessment Monte Carlo standard error was 0.00114 nats per report. All nine
leave-one-month-out estimates were below one, but the month bootstrap
includes one. Nine correlated months offer limited precision.

This reuses [previously examined forecasts](../challenge_issue/).
The ETAS gap includes differences in time and location. Earlier continuous
updates and this frozen-week task differ in several ways, so these data
cannot isolate the causal effect of report delay. The next replication
extends the same specification to November issues without tuning.

Run `python -m forecast_v511.run` from the repository root with NumPy and
pandas. This checks the original ledger and reconstructs [weekly ablations](ablation.csv)
and [paired comparisons](summary.csv) offline. Use `--write` only in a
checkout without these generated outputs. Run `python -m pytest -q challenge_issue forecast_v511`
for the regression tests.
