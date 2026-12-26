# V5.12 · November confirmed the count loss

The unchanged V5.10 correction **lost all five November issues** against
both matched controls. The first calibration stream expected 9.51 Southern
California M≥3 reports. The December 12 catalog contained 37. The learned
intensity already underpredicted the total before the correction.
Applying the correction made that shortfall larger.

| Reference | Expected reports | V5.10 gain per report | Paired 95% range | Second stream |
|---|---:|---:|---:|---:|
| Identical intensity × 0.95 | 11.04 | 0.8982 | 0.8881–0.9193 | 0.8925 |
| Identical intensity × 1.00 | 11.62 | 0.8668 | 0.8535–0.8952 | 0.8613 |
| Best of eight ETAS, regional | 10.62 | 0.8316 | 0.6269–1.0970 | 0.8263 |

The [frozen primary comparison](../../forecast_v512/PROTOCOL.md) lost
3.973 nats solely from changing expected counts. The gain is exp(total
paired log likelihood difference / reports). Its paired assessment error
was 0.00126 nats per report. Deleting each week in turn gave 0.8934–0.9060.
Against regional ETAS the deficit was 2.72 nats for counts and 4.11 for
conditional times and reporting cells. See the [weekly ledger](weeks.csv),
[count ablations](ablation.csv) and [all comparisons](summary.csv).

The intervals enumerate all 3,125 paired five-week resamples. Every draw
had reports. The best-of-eight row reselects the strongest fixed ETAS
entry per draw. Five adjacent weeks can share sequences, which this
bootstrap does not model. Its narrow count interval should not be
generalized to other periods. The weekly design is new for these dates,
though continuous experiments previously examined overlapping reports.

## Replication and release audit

Rebuilding from the original inputs reproduced all 38 February–October
issues, with zero maximum absolute difference in [every field](replay.csv)
and an exact revision audit match. This is an internal reproduction
using the same modeling code. The independent arithmetic and catalog
checks do not constitute external validation.

In the [five weeks preceding issue](revisions.csv), the latest historical
snapshots had 13 eligible M≥3 reports against 28 after revision. Of the
15 missing, 14 had origins at or after the snapshot time. Only one had
an earlier origin. These are input availability counts. The outcome
windows start at issue and total 37. Commit time approximates publication.
The last target week had just six days to mature. No comparison here
isolates delay from all other changes in the forecasting task.

Pooling [V5.11](../v5.11/) and November as a [secondary analysis](pooled.csv)
gave 144 reports over 43 issues. Gain against 0.95 was 0.9495
(0.9227–1.0079), and against the best ETAS entry, refitted adaptive,
0.7657 (0.5993–0.9936). These use ten issue months and 2,000 paired
resamples. The results do not support promoting the count rule for frozen
seven-day forecasts. A separate test will compare two publication
deadlines on identical future windows without tuning.

## Reproduce

Check the digests and recompute statistics offline from the repository root.

```bash
python -m forecast_v512.report
python -m pytest -q challenge_issue forecast_v511 forecast_v512
```

For the full replay set up [EarthquakeNPP and the pinned environment](../v5.4/REPRODUCE.md#earthquakenpp)
including QUAKE_WORKDIR, then run the following. The full run verifies
historical outputs before extending the forecast ledger. The final
optional command checks commit ancestry and catalog blob IDs using the
public GitHub API.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
python -m forecast_v512.run --archive "$out/annual" --output "$out/weekly"
python -m forecast_v512.report --folder "$out/weekly" --write
python -m forecast_v512.report --folder "$out/weekly"
python -m forecast_v512.verify_november forecast_v512/nov.csv "$out/annual"
```

Sources include the [Southern California Earthquake Data Center](https://doi.org/10.7909/C3WD3xH1)
and [Southern California Seismic Network](https://doi.org/10.7914/SN/CI).
