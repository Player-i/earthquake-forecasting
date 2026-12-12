# V5.5 · Reweighting, migration and weak signals

The primary forecast beat the matched V5.4 forecast on **four of seven**
reused California tasks. Median gain was **0.030%**. All seven paired
30-day 95% bootstrap intervals contained a tie. V5.4 stays the comparison
model. The [protocol](../../forecast_v55/PROTOCOL.md) was committed before
scoring. V3 remains the project reference.

| Task | Adaptive pool | Forward motion | Reverse motion | V5.5 vs V5.4 |
|---|---:|---:|---:|---:|
| ComCat M2.5 | 1.000315 | 0.999946 | 0.999988 | 1.000296 |
| SCEDC M2.0 | 1.000384 | 1.000012 | 0.999844 | 1.000407 |
| SCEDC M2.5 | 1.001429 | 0.999830 | 1.000036 | 1.001360 |
| SCEDC M3.0 | 1.002175 | 0.999656 | 1.000249 | 1.002013 |
| White | 0.999991 | 0.999851 | 0.999915 | 0.999943 |
| San Jacinto | 0.999898 | 0.999963 | 0.999948 | 0.999890 |
| Salton Sea | 0.999816 | 0.999842 | 0.999738 | 0.999784 |

All entries are exponentiated mean paired log likelihood differences per
catalog report, including the integral over space and time. A tie is one.
The motion change alone helped once. On SCEDC M3.0, pooling improved
the event term by 10.38 nats, but the additional expected count cost 5.90.
This motivated a separate test of daily count calibration. See the
[decomposition](benchmark/effects.csv), [paired intervals and integration
error](benchmark/summary.csv) and [motion support](benchmark/diagnostics.csv).

## Blind waveform scans

Neither hard nor soft station coincidence produced a new alert in **960**
weak injections on 320 post-event windows. Soft lost one existing alert
and hard lost seven, accounting for the entire +0.625 percentage point
difference in net change. In 320 unmodified test windows hard alerted 3
times, soft 6, the censored variant 6 and the time-shift control 33.
All had 16 alerts on 320 calibration windows. The four test sequences
and overlapping windows limit inference.

The soft cutoff was 0.91583. With even one station at or below the
provider threshold, the geometric mean could reach at most the cube
root of 0.5, about 0.794. Censoring subthreshold values therefore left
all decisions unchanged. The strongest injections added 18 soft alerts
versus four hard alerts. This does not establish sensitivity to weak
signals or any earthquake forecast gain. See the [scan rules](../../forecast_v55/WEAK.md),
[cutoffs](weak/thresholds.csv), [paired results](weak/summary.csv) and
[complete window scores](weak/ledger.csv).

## Reproduction

From the repository root, use the [V5.4 setup](../v5.4/REPRODUCE.md)
including the pinned EarthquakeNPP checkout and QUAKE_WORKDIR. Replace
its benchmark command with the following. Keep local panels outside git.

```bash
cache=$(mktemp -d)
python -m forecast_v55.panel --cache "$cache"
python -m forecast_v55.run --cache "$cache" --output "$cache/v55"
python -m pytest -q forecast_v55
```

The published run reused the earlier V5.4 fits and predictions through
the same pack function. It reproduced the parent block scores to within
2e−12 nats across all 480 blocks. The ratio calculation independently
reconstructed all parent arms to within 2.1e−10 nats. New fits can differ.
The [manifest](benchmark/manifest.json) records concurrent parent drift
and hashes. The forecast panel contains 75,062 target entries and 377,794
integration queries. Some catalogs overlap. Controls depend on the full
window and are used only for evaluation.

For the detector use the [separate V5.3 setup and data credits](../v5.3/README.md).
After its archive step, run the following. The published ledger is the
decompressed CSV.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m forecast_v55.weak --data "$base/data" --output "$base/weak"
```
