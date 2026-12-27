# V5.4 • What changes when the catalog is uncertain?

**V5.4 improved the retrospective likelihood per earthquake on all seven
California tasks relative to the matched V5.2 rerun.** The median improvement
was **0.38%**. Five of the seven paired 95% intervals excluded a tie under
both time-block lengths. The largest improvement was **1.55% on SCEDC M3.0**.

The median gain over adaptive ETAS reached **1.253×**. Salton Sea came closest
to the 1.5× goal at 1.472×. No point estimate reached that target.
Keep V3 as the reference. These experiments reuse overlapping historical
test periods. They cannot establish prospective performance or a ranking
against models outside these comparisons.

![Per-task changes from V5.2 with 180-day intervals, and gains over adaptive ETAS](gains.svg)

## Matched comparison

The [frozen plan](https://github.com/Player-i/earthquake-forecasting/blob/6932b22ba554b3d179677ec65a6dede5b77c682c/forecast_v54/PROTOCOL.md)
uses the same historical splits, fitted references, reporting cells, ETAS
control draws, training weights and count penalties within each pair. The
first two score columns are likelihood ratios per recorded event relative
to adaptive ETAS. The last column compares V5.4 directly with V5.2. A
percentage here is a change in likelihood, not the fraction of quakes predicted.

| Task | Targets | V5.2 rerun | V5.4 | Relative change (95% interval) |
|---|---:|---:|---:|---:|
| ComCat M2.5 | 21,889 | 1.28067 | 1.29434 | +1.067% (+0.800 to +1.285) |
| SCEDC M2.0 | 13,062 | 1.24806 | 1.25279 | +0.378% (+0.299 to +0.598) |
| SCEDC M2.5 | 5,464 | 1.16870 | 1.18151 | +1.096% (+0.099 to +1.456) |
| SCEDC M3.0 | 2,063 | 1.14180 | 1.15951 | +1.550% (+0.384 to +1.849) |
| White M0.6 | 24,080 | 1.24288 | 1.24659 | +0.298% (+0.079 to +0.459) |
| San Jacinto M1.0 | 4,400 | 1.31146 | 1.31345 | +0.152% (−0.100 to +0.395) |
| Salton Sea M1.0 | 4,104 | 1.46975 | 1.47203 | +0.156% (−0.002 to +0.326) |

The table uses paired 180-day groups, 2,000 bootstrap draws and seed 1.
San Jacinto and Salton Sea each have just five groups. The intervals are
pointwise and omit model-selection and numerical integration uncertainty.
Integration error is material for the two smallest gains. For Salton Sea
the gain is 0.00155 nats per event with a Monte Carlo standard error of
0.00083. The [full comparison](benchmark/summary.csv) includes both 30-
and 180-day intervals. [All 480 scored blocks](benchmark/blocks.csv)
include the final partial groups. The three SCEDC tasks overlap.

## Which ideas helped?

The benchmark inputs do not describe when each report first appeared or
how accurately it was located. We tested two **sensitivity models** based
on reports strictly earlier than the query. The models use no future
revision data, waveform templates or query magnitudes. They inherit V5.2's
assumption that earlier catalog events are available immediately.

* **Spatial smoothing.** Convolve an approximate source footprint with three
  Gaussian error scales. Let a learner use disagreement across scales, local
  concentration, centroid displacement and recency. This alone improved on
  geometry in four tasks, with a median ratio of 1.00593×.
* **Visibility.** Approximate a transient increase in the smallest visible
  magnitude after strong shaking. Estimate potential missing triggering
  activity and retain evidence that contradicts the threshold. This alone
  helped on one task, with a median ratio of 0.99855×. The time law adapts
  [earlier work on catalog incompleteness](https://academic.oup.com/gji/article-pdf/184/3/1214/1743928/184-3-1214.pdf).
  The capped gap and distance dependence are hypotheses.
* **Joint model.** Adding both sets of columns to geometry improved five
  tasks, with a median ratio of 1.00305×. None of the three additions
  consistently led on its own. See [feature definitions](../../forecast_v54/features.py).

The forecast averages six intensities. The first three comprise V5.2
(geometry, recovery and context). The other three use the additions above.
Every task uses the same weights. No arm was chosen by its test score.

### Separating model effects from averaging

For the same integrated count calculation, the log of an average intensity
at a target is at least the average log intensity. Let J be this difference
averaged over observed targets. The V5.4 minus V5.2 score is half of the
change in mean individual score between the new and original groups of
three, plus the change in J from combining six instead of three. The
expected-count terms cancel from J by linearity.

The averaging contribution increased on **all seven** tasks. On San Jacinto
and Salton Sea it overcame a decline in mean individual score. On SCEDC M3.0
the component and averaging terms were +0.00972 and +0.00566 nats per event.
An additional check removed each task's most favorable 180-day group.
The point gain remained positive for every task. See the
[decomposition and exclusions](diagnostics/averaging.csv). These are
explanations of the scores, not independent tests of a physical mechanism.

## What happened with actual release dates?

The [historical-release study](RELEASES.md) is a separate experiment.
The joint correction lost its first M≥3 next-day comparison by 1.33%.
Location correction by itself looked helpful over seven days, then lost
by 0.34% on 38 later weeks in 2026. On different 2023–25 dates, changing
only the daily count and retaining the original map gained 0.86% over
unmodified history for M≥3 over seven days. This exploratory gain is
concentrated in a few months. The archive forecasts use different inputs,
a simpler triggering model and fixed deadlines. Never multiply their
ratios into the EarthquakeNPP result.

See the [six primary contrasts](diagnostics/primary.csv), [monthly
contributions](diagnostics/months.csv) and [replay instructions](REPRODUCE.md).

## Reproducibility and limits

We checked the same 33 EarthquakeNPP inputs and 51 inherited source and
configuration files against the [previous manifest](../v5.2/manifest.json).
The [V5.4 manifest](benchmark/manifest.json) includes the largest discrepancy
from any of the original 15 V5.2 contrasts on each task. Five tasks matched
within 1e−10 nats per event. The maximum difference on White was 1.46e−7.

On SCEDC M2.0, V5.2 scored **1.24806×** in this run versus the archived
**1.24721×**. The largest previous-score discrepancy was 0.000686 nats per
event. It appears in the pooled score. The recovery learner also changed,
while the individual V3, geometry and context scores changed by less than
0.00000003 nats. V5.4 beat both versions, and the comparison uses the
stronger concurrent rerun. On the current query rows, repeating the recovery
learner at the archived three-thread setting gave identical multipliers
to the four-thread fit. We did not isolate the source of the difference
with the original archive. We preserve the original archived numbers.

A single-thread end-to-end SCEDC M3.0 rerun reproduced all 23 numeric
comparison rows within 3.4e−11. The three release replays reproduced the
published outputs byte for byte. These checks test numerical reproducibility.
Any promotion requires independent evaluation beyond the reused test periods.
