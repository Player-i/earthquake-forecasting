# A refitted adaptive challenger beats frozen V5.10 in 2026

The adaptive ETAS forecast with the same six boosted learners gained
**16.38% in likelihood per report** over frozen V5.10 in January–November
2026. It used six more years of observations than its 2020 fit and twelve
more than V5.10. Every version beat frozen V5.10 on this window, including
the two with online count updates. The
[symmetric follow-up](symmetric/README.md) tests the effect of also
refitting the regional model.

| Window | Reports | Raw | Carry updates | Reset updates | Denser integration vs strongest |
|---|---:|---:|---:|---:|---:|
| 2020–25 | 1,050 | 1.0257× | 1.0200× | 1.0200× | 1.0143× |
| Jan–Nov 2026 | 169 | **0.8593×** | 0.8664× | 0.8603× | **0.8783×** |
| November 2026 | 32 | 1.0523× | 1.0785× | 1.0502× | 0.9987× |

Each ratio is exp((frozen V5.10 log likelihood − challenger log likelihood)
divided by the number of reports). Values below one favor the challenger.
The strongest fixed challenger in January–November 2026 used no count update.
Its gain fell to 13.86% with denser integration. Expressed in the opposite
direction, V5.10 scored 14.07% lower on the primary calculation and
12.17% lower on the denser calculation.

The 2020–25 lead for V5.10 over the count-updated challenger has a
descriptive 95% interval of 0.965–1.096×, including a tie. The short
November result changed direction when the integration sample increased.
The [protocol](../../challenge_recent/PROTOCOL.md) keeps this asymmetric
test separate from the earlier frozen-fit comparison.

## What changed

We kept the [frozen-fit challenger’s six feature sets and tree settings](../challenge_ml/README.md).
Its adaptive ETAS background and all six boosted tree models now refit
twice. We used the [expanding-window ETAS procedure](../challenge_rolling/README.md)
and physically truncated the catalog before each fit. Every reported score
is for a window after the fitting cutoff. The 2026 model could learn
from reports scored during 2020–25. V5.10 retained its original pre-2014
fit, with the rolling count update active on the entire assessment.

| Evaluation | Fitting period, inclusive | Reports fitted |
|---|---|---:|
| 2020–25 | 1985–2019 | 13,217 |
| January–November 2026 | 1985–2025 | 14,267 |

The fit counts exclude the earlier auxiliary history. See
[fit settings, offsets and SHA-256 checksums](fits.json). All scores use
the same Southern California M3.0 reports, times, clipped 0.001° cells,
and continuous exposure windows as the original comparison. This is a
post hoc test using revised catalogs. Some revisions entered the archive
after the historical cutoff. The forecasts assume that earlier reports
were available at origin time. The gains describe a retrospective
replay and provide no independent evidence of real-time performance.

## How to read the ledger

The [block ledger](blocks.csv) and [paired results](summary.csv) include
three versions of the challenger.

* `recent_raw` uses the fitted model without count updates.
* `recent_online` carries the count correction over both windows. Its
  January 2026 forecast uses all 74 earlier blocks, including the last
  two days of 2025 scored under the earlier fit.
* `recent_reset` drops prior counts and exposure at the second refit.
  It agrees with the carried version throughout 2020–25, then starts
  2026 with scale one. Its first 2026 score equals the raw version.

The primary calibration stream starts at seed 5100. A second stream
starts at 6100 and is labeled `repeat`. The `dense_` columns keep the
fitted models and count updates fixed, averaging the exposure estimates
from eight new integration samples. The [calibration and event terms](adaptive.csv)
and [integration samples](adaptive_draws.csv) allow offline reconstruction
using the [same formulas](../challenge_ml/README.md). Numerical repeats
estimate integration sensitivity on the same data, without new outcomes.

The descriptive 95% intervals are for each fixed pair, using 2,000 paired
resamples of 180-day groups, including the final partial group. They
condition on retrospective fits and omit selection and integration
uncertainty. The short 2026 windows have no interval. November’s 32 reports
also enter January–November.

## Reproduction

From the repository root, check both historical refit boundaries against
the previous ETAS records and recompute all scores from stored aggregates.

```bash
python -m challenge_recent.report --check
python -m pytest -q challenge_recent
```

For the complete refit use Linux, GCC, OpenMP and the pinned project
environment, with the [EarthquakeNPP checkout](../v5.4/REPRODUCE.md#earthquakenpp)
in `QUAKE_WORKDIR`. The script verifies all 33 benchmark inputs and
the same seven annual revisions. It downloads missing annual snapshots.
The V5.10 side uses the checked [fresh fit](../challenge_ml/README.md).

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
python -m challenge_recent.run --archive "$out/annual" --output "$out/refit"
python -m challenge_recent.report "$out/refit" --check
```

Compare fitted offsets and log scores, since tree splits can vary
across processors. Data credit goes to [EarthquakeNPP](https://github.com/ss15859/EarthquakeNPP),
the [Southern California Earthquake Data Center](https://doi.org/10.7909/C3WD3xH1)
and the [Southern California Seismic Network](https://doi.org/10.7914/SN/CI).
