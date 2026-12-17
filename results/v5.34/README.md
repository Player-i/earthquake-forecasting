# V5.34 · The same California ensemble at higher target magnitudes

[Protocol freeze](https://github.com/Player-i/earthquake-forecasting/commit/d52633e512b554d734e61d60eed841cc5bd214b3) · [Paired results](summary.csv) · [Block totals](blocks.csv)

With a common magnitude distribution, the original ensemble assigned
more likelihood to the times and reporting cells of larger earthquakes
than the delayed ETAS control. Both thresholds passed the specified
two-period check. The 2026 M4+ estimate is based on only 18 targets.

| Reported target | 2020–25 | Targets | Jan–Nov 2026 | Targets |
|---|---:|---:|---:|---:|
| M3+ reproduction | 1.690 (1.580–1.811) | 1,050 | 1.451 (1.271–1.831) | 169 |
| M3.5+ | 1.740 (1.533–1.981) | 391 | 1.711 (1.397–2.514) | 51 |
| M4+ | 1.551 (1.246–1.921) | 100 | 1.965 (1.355–3.086) | 18 |

The score exponentiates the integrated natural log likelihood difference
per target. The 95% intervals use paired circular draws of two consecutive
blocks. Six-block intervals, four integration streams and the large-only
ETAS ablation are in the summary. All four streams favored the ensemble
at both higher thresholds in each period. The short 2026 panel has 12
blocks. The subsets overlap and the intervals are pointwise.

## What changed

Only the target changed. The original ensemble and both calibrated
ETAS forecasts from [V5.27](../v5.27/README.md) retain immediate
M3 history and the one-day simulated delay on smaller events. The
M3.5 and M4 raw cutoffs are 3.45 and 3.95. We scaled both cell rates
and total exposure by the same fractions, 789/2,063 and 195/2,063
respectively, estimated from 2014–19. Each model pays for every quiet
period. This tests how well the M3 forecasts locate larger events
under a common assumption about magnitude. It gives no evidence for
an ability to predict an earthquake's magnitude conditional on occurrence.

Previously examined, revised catalogs limit interpretation. These
results cannot establish real-time performance or replace external
replication. They describe continuous likelihood, separate from USGS
weekly probabilities.

## Replay

Build the [V5.27 catalog](../v5.27/README.md#reproduce) in an external
temporary directory. Set archive to the extracted private December 12
Earthquake10x snapshot. The script authenticates the saved query and
prediction files, matches times and cells, and checks that every M3
block agrees with the V5.27 comparison to within 0.000001 nats.
The archived ensemble is fixed. There is no learner retraining.

~~~bash
python -m forecast_v534.run "$tmp/events.csv" "$archive"
python -m pytest -q forecast_v534
~~~
