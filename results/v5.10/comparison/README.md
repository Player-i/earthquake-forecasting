# V5.10 against six ETAS alternatives

**V5.10 had 40.64% higher median likelihood per report than the strongest
ETAS alternative tested.** The strongest alternative at all three thresholds
was adaptive-background ETAS with the same 30-day count update as V5.10.
The previous 52.88% comparison used adaptive ETAS without that update.

| Magnitude cutoff | Reports | Against original adaptive ETAS | Against updated adaptive ETAS | 95% interval for updated comparison |
|---|---:|---:|---:|---:|
| M2.0 | 8,051 | 1.529× | 1.406× | 1.339–1.460× |
| M2.5 | 3,074 | 1.533× | 1.411× | 1.335–1.485× |
| M3.0 | 1,050 | 1.398× | 1.332× | 1.243–1.421× |

Here 1.0× is a tie. We exponentiate the difference in full point-process log
likelihood divided by the report count. This rewards concentration where and
when reports occur and charges the model for its expected count across the
region and period. The percentage describes that score. It does not measure
the fraction of earthquakes identified.

## Why the number changed

V5.10 corrects its regional rate after each complete 30-day period.
Our original baseline adapted the spatial background but did not make this
count adjustment. We gave each of three ETAS forecasts the same update rule,
using its own integrated count. The original forecasts were also retained.

| Forecast compared with V5.10 | M2.0 | M2.5 | M3.0 |
|---|---:|---:|---:|
| Adaptive background | 1.529× | 1.533× | 1.398× |
| Adaptive background with count updates | 1.406× | 1.411× | 1.332× |
| Regional refit | 1.696× | 1.774× | 1.697× |
| Regional refit with count updates | 1.624× | 1.683× | 1.634× |
| EarthquakeNPP parameters | 1.685× | 1.761× | 1.677× |
| EarthquakeNPP parameters with count updates | 1.637× | 1.696× | 1.634× |

All entries are V5.10 divided by the indicated alternative. The third
specification transfers [EarthquakeNPP](https://github.com/ss15859/EarthquakeNPP/tree/26d18048e1ca8ff2b02c7016b993de48ed0760f5)
parameters to our corrected reporting cells and regional integration rule.
The original fit used the upstream catalog preprocessing. The reported
ratios cannot be combined with published results using different dates,
point locations or spatial integrals.

The three thresholds overlap. Each bootstrap draw used the same calendar
groups across all tasks and selected each task's best whole-period rival.
The median gain was **1.406×**. Its descriptive 95% interval was
**1.330–1.457×** with 180-day groups and **1.337–1.460×** with 30-day
groups. The six alternatives belong to one model family. The retrospective
catalogs assume revised reports were available immediately at origin time.
These intervals omit model selection on previously examined data and
uncertainty from forecasting on unrevised reports. No worldwide ranking follows.

## Reproduction and checks

The [comparison plan](../../../forecast_comparison/PROTOCOL.md) preceded
the new calculations. The published run reused the checked V5.9 fits
and integrated cell logs for the adaptive and regional controls. We also
recomputed the adaptive cell logs and independently accumulated the updated
scores in time order. The largest difference was below 3e−12 nats per block.
A second V5.10 calibration stream gave 1.407×, 1.411× and 1.333× against
updated adaptive ETAS. The second stream's assessment Monte Carlo error was
not archived separately. Its field is left blank.

Use the [V5.9 setup](../../v5.9/REPRODUCE.md) from the repository root.
The first command checks the stored results. The second regenerates all
three sets of ETAS scores alongside the verified V5.10 ledger.

```bash
python -m pytest -q forecast_comparison
out=$(mktemp -d)
python -m forecast_comparison.run --archive "$out/annual" --output "$out/comparison"
```

See [paired scores](summary.csv), [joint resampling](joint.csv),
[all 222 blocks](blocks.csv) and [source and output hashes](manifest.json).

## Extending the comparison

The next joint time-and-location challenger is [ST-NKF](https://github.com/zhancx-edu/NeuralKernelFunction).
Train on the same pre-2014 data, freeze all model choices and give every
model identical catalog access and scoring. Evaluate additional dates with
timestamped input releases, predictions saved before outcomes, a fixed
closing date and an independent rerun. Report every challenger and the
strongest head-to-head comparison, including losses.

The [CSEP California database](https://doi.org/10.1038/s41597-025-05766-3)
supports a separate daily comparison with archived forecasts. Match its
forecast deadlines, magnitude and depth cutoffs, cells and coverage.
A model updated after each report must first produce a fixed next-day
forecast without access to within-day observations. Keep this experiment
separate from the conditional likelihood scores above.
