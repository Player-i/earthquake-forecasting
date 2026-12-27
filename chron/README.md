# Reproduce the chronological M4+ study

Start with the [findings](../results/chron/README.md), [four-page brief](../results/chron/M4-chronological-review.pdf) and [protocol](PROTOCOL.md). Earlier studies are included to preserve the selection history. Their conclusions apply to those earlier experiments.

## Fast historical audit

From the repository or extracted package root with Python 3.13, the following command needs only the standard library.

```sh
python -m chron.audit
```

This implementation independently replays probability pooling from the recorded proposal matrix, the rolling selection and the January weights. It checks the 30-step ledger, paired point scores and mathematical limits. Use the commands below to regenerate the proposal matrix, prior controls and uncertainty estimates.

## Reproduce from stored inputs

Use a fresh copy of the package. Keep its SHA256SUMS file for verification. We ran Python 3.13.5 with NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1 and pytest 9.1.1. Use the supplied requirements. Stored issue-time forecasts are sufficient for this replay. No network access, model fitting or external verification labels are required once dependencies are installed.

```sh
export QUAKE_ROOT="$PWD" QUAKE_WORKDIR="$HOME/quake-work"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install -r requirements.txt
python -m chron.engine
python -m chron.study
python -m chron.checks
python -m chron.audit
python -m chron.refresh --freeze
python -m chron.recount
python -m pytest -q chron m4binary m4 oaf stockman results/m4/test_check_autumn.py
sha256sum --quiet -c SHA256SUMS
```

The locked recipe and benchmark use exact hashes. Platform, BLAS or scientific library changes can alter low-order numerical digits. Do not replace the reference traces to make a mismatch disappear. The PDF is already included. To rebuild it separately use ReportLab 4.4.9 and Liberation fonts under /usr/share/fonts/truetype/liberation and run `python results/chron/report.py`.

## Original records

The [USGS panel workflow](../oaf/README.md) describes the public SciScape source, original transfer, catalogs and checkpoints. The [Stockman analysis](../stockman/README.md), [joint correction](../m4/README.md) and [binary search](../m4binary/README.md) give the earlier steps. The package includes neither trained pickle files nor the full external archive. Only load trusted local checkpoints you generated yourself.

The bundled recount verifies the three [raw files](../results/chron/source/manifest.jsonl), issued probability, catalog coverage, counts, clocks and single-case score using the recorded mainshock aliases. To verify those aliases and cross-check the issued probability against the separate older archive, use the pinned versions_qc.csv.gz and scored.csv.gz from the USGS panel workflow.

```sh
DATA="$QUAKE_WORKDIR/oaf/files/data"
python -m chron.archive "$DATA"
```

The two historical autumn issues remain a separate exercise. For a new offline query vintage supply both complete EVENT.targets responses in the format described by [the earlier refresh code](../m4binary/refresh.py). The command checks for both cases before scoring. Without the targets option it requests the responses from USGS. Use a new output path and keep the results separate. California has already been reviewed as an individual case.

```sh
python -m chron.refresh "$DATA" NEW_OUTPUT --targets DIRECTORY
```

See [FUTURE.md](FUTURE.md) for distinct new cohorts. No collection, publishing or scheduling occurs when reproducing the stored results.
