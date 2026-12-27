# Reproduce the weekly M4+ correction

[Findings](../results/crossfield/README.md) · [Study design](PROTOCOL.md) · [Calibration parameters](../results/crossfield/coefficients.json) · [Selection weights](../results/crossfield/weights.json)

## Use or audit the frozen model

The [portable correction](portable.py) runs on Python 3.11 or later with the standard library. It expects the original SCEDC30 learned ETAS probability for this week, computed at the decision cutoff. Supply the actual mainshock magnitude, nested early M3+ and M4+ counts in the same region, and elapsed days from origin to the catalog cutoff and forecast start. The model was developed for active sequences at 48 hours. Its target is the next seven days from the specified start. It does not take USGS probabilities, raw coordinates or subsequent events. A synthetic example gives approximately 0.144727.

```python
from crossfield.portable import predict
risk = predict(learned=0.10, n3=4, n4=1, mag=5.2, age=2.0, start=2.01)
```

Run `python -m crossfield.audit` from the extracted archive root. This uses the standard library to check chronological selection, disjoint identifiers and all 45 point-score comparisons. It expects the bundled result tables and requires no network, checkpoints or catalog files.

## Reproduce fits and uncertainty from supplied data

Run in a new extracted copy. The reference build used Python 3.13.5, Linux, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, PyArrow 22.0.0 and the supplied requirements. Use one BLAS and OpenMP thread. The reference files are compared byte for byte. A platform change may affect final rounding. Reproducing the fits operates on saved inputs and cannot restore a previously unused test.

```sh
export QUAKE_ROOT="$PWD" QUAKE_WORKDIR="$HOME/quake-work"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=2
python -m pip install -r requirements.txt pyarrow==22.0.0
sha256sum --quiet -c SHA256SUMS
python -m crossfield.search select
python -m crossfield.diagnostics
python -m crossfield.export
python -m crossfield.evaluate --score dced46e48263fbb8ff6adb41bef3a7e98e2567054a67c58720ca50b98502e20e
python -m pytest -q crossfield independent chron m4binary m4 oaf stockman results/m4/test_check_autumn.py
sha256sum --quiet -c SHA256SUMS
```

The [diagnostic](diagnostics.py) repeats all development fits, checks the forward forecasts and records optimization status. The [export](export.py) transforms the two selected regressions into raw feature units. The portable code embeds those parameters. The tests compare its predictions with the original code on all training, replay and issued rows to within 1e−12. The [brief source](../results/crossfield/report.py) uses ReportLab 4.4.9 and Liberation fonts.

## Rebuild from raw catalogs

Use the [original transfer setup](../oaf/README.md) for the V5.23 data under `$QUAKE_WORKDIR/oaf/files/data` and locally generated trusted model checkpoints under `$QUAKE_WORKDIR/stockman/queries`. Only load trusted pickle files. The full source catalogs and trained checkpoints stay outside the package. Preserve the extracted results for agreement checks.

* Save the three worldwide [catalog CSV files](https://github.com/helloworlddata/usgs-earthquakes/tree/88889b3ed74f60734402957b8b4ced11ff98004f/catalog) for 2010 through 2014, 2015 and 2016 under `swarm/old` relative to the work directory. Remove the prefix `usgs-earthquakes-worldwide-` to match [older.sha256](older.sha256).
* Save the [monthly catalog parquet files](https://github.com/Vaishu2524/quake-pipeline/tree/0c2a46b972c14922c10f7d6cc182331586239e6a/data/events) for 2022–23 under `independent/dev` with the [previous hashes](../training_week/catalog.sha256). Skip the 2024 files. Put January–November 2025 and January–September 2026 under `swarm/test` with the [held-out hashes](newer.sha256).
* Copy [early.json](../results/crossfield/early.json) to `swarm/early.json`. Resolve its 92 paths relative to the [pinned USGS product archive](https://github.com/tjnewton/llm-aftershock-forecast/tree/8417592480cfe9dcf6aa5100a1ca912175d280f4/data). Save each unmodified file by basename under `swarm/first`. For an additional check, pass `--manifest` followed by the archive's complete `data/manifest.jsonl` to the history command.

```sh
W="$QUAKE_WORKDIR"
python -m crossfield.history "$W/swarm"
python -m crossfield.cohort train "$W"
python -m crossfield.search lock
python -m crossfield.search select
python -m crossfield.cohort test "$W"
python -m crossfield.evaluate
python -m crossfield.evaluate --score dced46e48263fbb8ff6adb41bef3a7e98e2567054a67c58720ca50b98502e20e --test "$W/swarm/test"
python -m crossfield.recount "$W/swarm/test"
python -m crossfield.audit
```

The two cohort commands run four transfer workers. The [independent recount](recount.py) verifies the 20 pinned months, trigger metadata, clocks, radii, 24-hour and 48-hour nested counts and weekly labels for the supplied rows. It does not establish inventory completeness. The selection digest is `8685a3086a2f300b519e88aaf0ab7497539ad6b05c7e403c3ec3f871f8588d12`. The [forecast digest](../results/crossfield/lock.json) is supplied explicitly to scoring. Internal files demonstrate consistency only.

## Future issued comparison

The [separate workflow](prospective.py) accepts the same files, clock units and external attestations as the [calendar workflow](../chron/FUTURE.md) and [release schemas](../m4binary/EXTERNAL.md). Use an entirely new directory. The earliest eligible start under the existing reservation is April 1, 2027 UTC. Choose the complete calendar in advance. Freezing a study requires independent dated evidence of the plan and every saved forecast before its week starts. Compute and retain the primary correction before closing. The inherited checks include the old chronological forecast for comparison. The primary metric is `crossfield.gain` against issued USGS on all active releases with a goal of 1.30.

```sh
DATA="$QUAKE_WORKDIR/oaf/files/data"
python -m crossfield.smoke "$DATA"
mkdir forecasts
python -m crossfield.prospective begin "$START_MS" "$END_MS" plan.json
python -m crossfield.prospective issue plan.json "$PLAN_SHA" "$DATA" one_issue.csv one_release.csv forecasts
python -m crossfield.prospective close plan.json "$PLAN_SHA" "$DATA" issues.csv releases.csv forecasts receipts.csv controls.csv labels.csv report.json
```

The smoke test uses synthetic issues and simulated clocks. For live work use the printed plan digest without surrounding quotation marks for `PLAN_SHA`. Repeat the issue command for every active first release as soon as it is publicly indexed. Keep the complete inventory including inactive releases. Obtain independent timestamps on each digest and supply `receipts.csv` with `id,sha256,attested_ms`. A missed deadline must be disclosed. Wait for calendar end plus 35 days and independently verify all USGS controls and mature outcomes before the single close. Never extend the calendar based on a score. The local program cannot independently prove inventory completeness or timestamp authenticity. There is no monitoring, automatic publication or live registration in the package.
