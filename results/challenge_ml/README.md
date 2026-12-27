# Does V5.10 still lead when adaptive ETAS gets the same boosted trees?

**Yes, with a smaller margin.** On Southern California M3.0, V5.10
gained **13.94%** and **8.10%** in likelihood per report over the
better of the two adaptive challengers in each period. The earlier
[comparison with unboosted ETAS](../forecast_external/deep/README.md)
gave 33.23% and 24.42% against the strongest ETAS variant. That gap
overstates the margin against a similarly expressive model.

| Period | Reports | Adaptive ETAS + boosting | With count updates | 95% interval vs updated |
|---|---:|---:|---:|---:|
| 2020–25 | 1,050 | 1.1599× | **1.1394×** | 1.0715–1.2234× |
| Jan–Nov 2026 | 169 | **1.0810×** | 1.0814× | — |

The ratios are exp((V5.10 log likelihood − rival log likelihood) / reports).
Bold marks the stronger rival in that window. The 2026 rivals were
separated by only 0.0704 nats in total and swapped order under denser
integration. V5.10 beat the count-adjusted challenger in 54 of 74 blocks
in 2020–25 and 9 of 12 blocks in 2026.

With eight new, denser integration samples, V5.10 gained **12.21%** and
**10.44%** over the count-adjusted challenger. In those runs the ratios
ranged from 1.107× to 1.139× and from 1.058× to 1.152×, respectively.
These are repeated numerical estimates on the same data. The model
ranking held, but numerical uncertainty limits the precision of the margin.

## What was held fixed

We followed the [frozen comparison](../../challenge_ml/PROTOCOL.md) on
Southern California reports with magnitudes of at least 3.0 after rounding
to tenths. Both sides fit the same six boosted tree models to reports
from 1985 through 2013. The fitting script reuses the
[SCEDC choices](../earthquakenpp/info_SCEDC_30.json), including the blend
weight and the tree size. The adaptive competitor replaces the underlying
regional ETAS with [adaptive ETAS](../../forecast_v4/npp/adaptive.py),
including its fitted triggering parameters, background and control sampling
distribution. Each background uses its own training controls. The adaptive
fit uses the [fixed fifth-neighbor bandwidth with a 0.05 km floor](../earthquakenpp/info_adaptive_SCEDC_30.json).
We gave the models equal capacity and kept the original settings.
Both ETAS fits use the same pre-2014 reports as the boosting step.
In particular, the adaptive spatial background includes kernels centered
on those training locations. This can change the distribution of features
between training and testing. A separately tuned or cross-fitted adaptive
competitor could perform differently.

The histories include 2014–19, without refitting. Both models use the
[recovered observations and 0.001° cells](../../forecast_v52/PROTOCOL.md),
the [annual revisions](../../forecast_v59/PROTOCOL.md) and the
[2026 continuation](../../forecast_external/PROTOCOL.md). The count scale
starts at 1.0 in 2020 and carries through January 2026. The two-day tail in
2025 and four-day remainder in October 2026 count as full updates for the
next period. Revised reports are treated as available at origin time.
The test is retrospective, and the earlier outcomes were known during
benchmark design. This comparison cannot establish real-time performance
or superiority over methods outside it.

## Audit the calculations

The [paired ledger](blocks.csv) reports log likelihoods in nats, including
quiet periods. For each model and block let *B* be the ETAS log likelihood
after the regional count penalty, *R* the sum of log boost factors at
the observed cells, *N* the number of reports, and *s* the scale at
the start of the block. Let *W* be the sum of assessment weights and *G*
the sum of those weights times the boost. Our estimated log likelihood is

$$B + R + N\log(s) - (sG-W).$$

The exact base term already charges for the base forecast. The sampled
term estimates only the correction. With completed counts *n* and
separately estimated completed boosted exposure *m*, the next scale is
$(200+n)/(200+m)$ clipped to $[0.6,1.5]$. The raw challenger keeps *s*
equal to one. Both forecasts draw two controls per expected report for
calibration, rounded per block with at least one. The primary path uses
seed 5100 plus the closed block index. The second path starts at 6100.

The [regional](regional.csv) and [adaptive](adaptive.csv) tables contain
the two base scores, log boosts and prior-block calibration masses.
The [regional samples](regional_draws.csv) and
[adaptive samples](adaptive_draws.csv) give *W* and *G* for each integration
seed and block. The primary assessment uses five controls per expected
report with seed 104 in each era. The denser calculation holds the fits,
calibration and event rewards fixed and averages the eight estimates from
seeds 8600–8607, each with ten controls per expected report. In the
[summary](summary.csv), the Monte Carlo standard error is the sample
standard deviation of the eight paired differences in log score per
report divided by the square root of eight. This measures integration
noise alone.

We resampled consecutive six-block groups in 2020–25, retaining the final
short group, with 2,000 paired draws and seed 1. The 95% percentile ranges
are descriptive and conditional on the catalogs, fits and numerical
estimates. The 2026 period has too few groups for an informative interval.

## Reproduce

The quick check rebuilds all 86 paired blocks and summary rows from the
stored statistics using NumPy and pandas. It checks both ETAS fits and
both V5.10 paths against the previously archived scores. Run from the
repository root.

```bash
python -m challenge_ml.report --check
python -m pytest -q challenge_ml
```

To refit on Linux, follow the [V5.4 setup](../v5.4/REPRODUCE.md)
through the pinned EarthquakeNPP checkout and retain its
`QUAKE_WORKDIR`. The runner verifies all 33 benchmark inputs and the
seven annual snapshots, downloading missing annual files. This run used
Python 3.13.5 and one computation thread.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
python -m challenge_ml.run --archive "$out/annual" --output "$out/refit"
python -m challenge_ml.report "$out/refit" --check
```

The replay stops on base or V5.10 drift above 0.000001 nats per block.
Compiler and hardware differences can affect tree splits. If such a check
fails, compare the [training offsets](offsets.json) and block statistics
before interpreting any differences.

Catalogs from [EarthquakeNPP](https://github.com/ss15859/EarthquakeNPP),
the [Southern California Earthquake Data Center](https://doi.org/10.7909/C3WD3xH1)
and the [Southern California Seismic Network](https://doi.org/10.7914/SN/CI).
