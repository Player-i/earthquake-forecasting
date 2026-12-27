# V5.10 · Learn the regional event count from completed periods

**Updated comparison.** Giving adaptive ETAS the same 30-day count rule
reduced V5.10’s median lead from 52.88% to **40.64%** on the same reports.
See the [six matched comparisons](comparison/README.md). The original
results below retain the previous adaptive ETAS baseline.

**The learned count correction beat the fixed 5% reduction on all three
later Southern California tasks.** It improved the likelihood per report
by 0.66%, 1.80% and 1.81% respectively. All six 95% paired intervals for
this comparison excluded a tie, using both 30- and 180-day blocks. The
second integration sample also improved all three point scores.

| Threshold | Observed | Estimated V5.4 count | Estimated V5.10 count | V5.10 / V5.4 | V5.10 / fixed reduction | V5.10 / adaptive ETAS |
|---|---:|---:|---:|---:|---:|---:|
| M2.0 | 8,051 | 9,572 | 7,912 | 1.01484 | 1.00660 | 1.52875 |
| M2.5 | 3,074 | 3,968 | 3,080 | 1.03156 | 1.01798 | 1.53307 |
| M3.0 | 1,050 | 1,353 | 1,151 | 1.03156 | 1.01811 | 1.39793 |

These counts integrate conditional intensities along the realized history
over 2020–2025. They are not six-year forecasts issued in 2020. Each score
ratio is the exponential of a paired log likelihood difference per report,
including the penalty for predicted events. One is a tie.

The point estimates exceed 1.5× adaptive ETAS at M2.0 and M2.5. Neither
clears 1.5× at the lower 95% bound. M3.0 remains below the target. These
three nested windows differ from the original seven-task benchmark.

| Threshold | 95% interval vs fixed reduction | 95% interval vs adaptive ETAS | Repeat vs fixed reduction |
|---|---:|---:|---:|
| M2.0 | 1.0012–1.0126 | 1.4744–1.5847 | 1.00670 |
| M2.5 | 1.0091–1.0274 | 1.4528–1.6223 | 1.01833 |
| M3.0 | 1.0071–1.0325 | 1.3086–1.5041 | 1.01833 |

Intervals above use 180-day block resampling. See the [full score table](benchmark/summary.csv)
for 30-day results, the V5.8 comparison and conditional Monte Carlo errors.

## What changed

V5.4 consistently overestimated the later regional counts. In
[V5.9](../v5.9/README.md), changing the overall scale explained the
entire gain. The added spatial and pooling adjustments failed to improve
that simpler alternative. V5.10 keeps the conditional V5.4 location map.
At the end of each 30-day block, it independently estimates how many events
V5.4 expected in that block. Divide cumulative observed reports plus 200
by cumulative expected reports plus 200. Limit the ratio to 0.6–1.5 and
multiply V5.4 by it for the next block. The first forecast is unchanged.
The two-day final block receives the update from the last completed period.

![Learned multiplier by task and time](multipliers.svg)

The orange curve repeats the calculation with independent integration
points on the same observations. It is a numerical sensitivity check.
The evaluation points never determine the adjustment. No forecast needs
future reports for the update under the immediate-report convention.

## Evidence and limits

The first later M3.0 result informed this design. The [protocol](../../forecast_v510/PROTOCOL.md)
was frozen before any V5.10 comparisons. The other thresholds include many
of the same earthquakes. Earlier studies examined some of these periods.
The annual releases retain local earthquakes and are revised after the
events. We assume immediate access to those revised reports. Differences
in catalog construction may contribute to the apparent overprediction.
The intervals describe historical variability conditional on the realized
updates. They do not cover model selection, future catalog changes or full
uncertainty in the rate-estimation path.

The result warrants testing on independent dates with realistic report
availability. No live deployment or change to the project's V3 reference.
The next comparison should hold the multiplier rule fixed and measure
how much of its gain survives using only reports available at issue time.

The [reproduction guide](../v5.9/REPRODUCE.md) includes data sources,
commands and checks. The verifier reconstructs all 222 block updates for
each stream, scores both paths and checks shared V5.9 forecasts. A separate
single-thread M3.0 run from the original inputs matched every numeric
summary field to within 3e−11. See [update history](benchmark/state.csv),
[score components](benchmark/effects.csv), [integrated counts](benchmark/diagnostics.csv)
and [manifest](benchmark/manifest.json).
