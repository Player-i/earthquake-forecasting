# What did the release history add?

**Changing the forecast count and keeping the original map was the most
promising test.** On 462 additional dates, the resulting forecast improved
the likelihood per M≥3 event by 0.86% over unmodified history and by 1.66%
over using delayed reports for both counts and locations.

We designed this follow-up after looking at two other sets of dates. Its
evidence is exploratory. These are scores for a separate, daily triggering
model, so they cannot be added to the EarthquakeNPP results.

## Three decisions, in order

The main score is the sum of log probabilities or intensities in the cells
with earthquakes, less the expected number of earthquakes across **all**
cells and days. We compare the difference per recorded earthquake and
exponentiate. One is a tie. Intervals below use 2,000 resamples of whole
issue months. They are pointwise, and sequences can persist across months.

| Frozen question, M≥3 | Days | Events | Quiet days | Ratio to unmodified (95% interval) | Without busiest month | Decision |
|---|---:|---:|---:|---:|---:|---|
| Both corrections, next day, 2023–25 | 66 | 27 | 52 | 0.98675 (0.95037–1.00743) | 0.97364 | Missed |
| Location correction, seven days, 2026 | 266 | 90 | 207 | 0.99663 (0.99325–0.99991) | 0.99676 | Missed |
| Count correction alone, seven days, other 2023–25 dates | 462 | 176 | 345 | 1.00856 (1.00182–1.01604) | 1.00871 | Passed this screen |

1. **[Original comparison](../../forecast_v54/PROTOCOL.md).** Joint correction
   beat a fixed 1 km blur by 2.64% but lost to unmodified history. Its count
   score rose by 0.01487 nats per event, while its spatial score fell by
   0.02821. At a secondary horizon, learned location correction alone gave
   1.00860× for seven days. [Daily scores](releases/daily.csv) and
   [all contrasts](releases/summary.csv).
2. **[Chronological follow-up](../../forecast_v54/CONFIRMATION.md).**
   We reused the exact [saved calibration](releases/calibration.json) on
   38 weekly issues from February through October 2026. The location model
   beat fixed blur by 10.44%, but lost to unmodified history. The earlier
   location gain did not replicate. Only nine issue months contribute.
   [Daily scores](confirmation/daily.csv) and [comparisons](confirmation/summary.csv).
3. **[Count-only follow-up](../../forecast_v54/COUNT_ONLY.md).** The first
   two tests suggested that the count and location signals could disagree.
   We forecast other dates, fixed the same calendar rule throughout, and
   required improvement over both parents with and without the busiest month.
   [Daily scores](count_only/daily.csv) and [comparisons](count_only/summary.csv).

## Why separate count from location?

Write a cell forecast as the regional expected count times the conditional
probability of the cell. Replacing just the first factor scales all cells
together. The new log score combines the delayed-report model's count score
and the original model's location score exactly, including on quiet days.

On the additional dates, the seven-day M≥3 comparison yielded the following.

* Relative to unmodified history, the total gain was **1.5003 nats**.
  Days with events contributed 1.2173 and quiet days 0.2830. The forecasts
  expected 170.03 events, compared with 170.16 before the change and 176
  recorded. The daily distribution mattered more than the aggregate count.
* Relative to adjusting both the regional count and where it is allocated
  through delayed reports, keeping the original map gained **2.8923 nats**,
  or 1.01657× (1.00688–1.02523). Removing May 2024, the busiest month,
  left 1.01473×.
* The count-only model won 23 of 33 months over unmodified history. In an
  additional sensitivity check, April 2023 alone contributed 55% of its net
  gain. Removing April left 1.00437×. Year-specific gains fell from about
  1.0146× in 2023 to 1.0084× in 2024 and 1.0016× in 2025.
* At M≥2.5, the seven-day gain over unmodified history was 1.00559×.
  The one-day gains were 1.00934× at M≥3 and 1.00371× at M≥2.5. Thresholds
  and horizons overlap. They should not be treated as independent replications.

The other 2023–25 dates are disjoint from the original target days. They can
share earthquake sequences and input histories. The design followed inspection
of the 2026 labels. A credible next test requires dates beyond this analysis
and publication of forecasts before their outcomes are available.

## What information was available?

We used 266 unique [SCEDC archive](https://github.com/SCEDC/SCEDC-catalogs)
files with pinned hashes. Commit timestamps serve as proxies for availability.
A daily file can lack recent reports even when its commit is fresh. We never
insert later events into an earlier issue's history. The most recent annual
reference used for fitting was available on January 31, 2023, before the first
evaluation issue on February 6, 2023. Later labels are reference releases and
can change again.

* **Training.** A 2017 spatial background, then 87 issued histories from
  2018 and 2020–22. The [2019 pilot](../../research/ridgecrest/README.md)
  was excluded. Of 159,160 matched ID/issue pairs, 96.13% retained their
  horizontal coordinates, 2.94% moved up to 1 km and 0.93% moved farther.
  A report can occur in multiple overlapping histories. The fitted extra
  per-axis spreads were 0, 0.353 and 4.975 km in the respective pooled
  components. We learned conditional mixtures with partial pooling. The
  [location codes](https://scedc.caltech.edu/eq-catalogs/docs/scec_dc.html)
  are inputs, with fallback for other values.
* **Coverage.** We used the 6th and 20th of February through December, then
  Sundays in 2026, and finally the 13th and 27th in the complementary
  sample. Two dates lacked a snapshot within 36 hours, November 6, 2018
  and April 19, 2026. The last two days of each December 27 forecast use the
  following year's catalog. The 2026 labels use the December 12 UTC snapshot.
* **Sources.** Reports from the preceding 30 days must predate the selected
  commit. We align IDs before applying magnitude or box restrictions.
  Later-only records measure backfill, which includes reclassification and
  identity changes. A quake absent from both files cannot be identified.
  The upward-only correction adjusts exposure near existing reports. It
  cannot recover a completely unreported cluster.
* **Forecasts.** Predictions are fixed at midnight UTC for each horizon.
  We use a direct triggering approximation and a fixed background in place
  of the benchmark's continually updated ETAS model. The training selection
  chose a 1.5 km base width, except for next-day M≥2.5, where it chose 0.5 km.
  [Full method](../../forecast_v54/PROTOCOL.md).

[Southern California Earthquake Data Center (2013), Caltech](https://doi.org/10.7909/C3WD3xH1).
See the pinned [background](../../forecast_v54/background.csv),
[training and initial evaluation](../../forecast_v54/releases.csv),
[2026](../../forecast_v54/confirmation.csv) and
[complementary dates](../../forecast_v54/complement.csv).
