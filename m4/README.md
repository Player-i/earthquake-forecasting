# Weekly forecasts for active aftershock sequences

[Results and decision](../results/m4/README.md) · [Selection protocol](PROTOCOL.md)

## Quick audit

From the repository root, run `python -m m4.audit`. This uses Python's
standard library and recomputes point estimates from the saved forecasts.
The code for the original transfers remains in [oaf](../oaf/README.md).

## Model

The two starting probabilities come from the earlier 30-round SCEDC fit,
trained through 2013 and transferred to USGS weekly forecast circles.
The input catalog starts at M3. Original USGS releases provided counts,
geometries and clocks. The cached archive lacks individual aftershock
locations and times. The inherited transfer averages over hypothetical
histories consistent with the observed magnitude bins and integrates
subsequent ETAS branching. It uses the same samples for uncorrected and
learned forecasts. All results are retrospective.

Let `b = P(M4+)` and `s = P(M3-only | no M4+)`. The three class
probabilities are `(1-b)(1-s), (1-b)s, b`. For active sequences the
dedicated correction adds a linear term to logit(b), keeping s fixed.
The predictors are a constant, mainshock magnitude minus 5.5, the
published completeness magnitude minus 3.5 and the logarithm of
`(1+n4)/(1+0.1*n3)`. Centered predictors have absolute caps of
1.5, 1 and 1.5 respectively. Gaussian prior means are 0, 0.50, 0.35
and 0. Prior standard deviations are 0.50, 0.60, 0.50 and 0.35.
These regularization choices reflect the small number of M4+ outcomes.

The [coefficient path](../results/m4/parameters.csv) is refit by penalized
Bernoulli likelihood after each active historical week matures. A row
can use only parameter dates no later than its issue catalog cutoff.
The 28-day allowance is measured from week end. A precomputed path
represents chronological training with a retrospective outcome archive,
so final catalog revisions can differ from labels available in real time.
The search uses only active development sequences. Some agents drafted
candidates concurrently. Each candidate is applied in order to the
incumbent and scored by the same program. The two external panels are
excluded from calibration and search. Inactive rows always retain the
starting probabilities.

## Reproduction

Use the repository Python 3.13 environment and requirements. The USGS
archive and transfer checkpoints are described in the [earlier workflow](../oaf/README.md).
Use a copy of the package to preserve the original outputs. Set DATA to
the extracted files/data folder. The historical and external base forecasts
are included. The transfer command requires trusted local refits of both
SCEDC M3-history models. The late transfer extends the ETAS integration
table for three forecasts whose horizons extend beyond day 100.

```sh
export QUAKE_ROOT="$PWD"
export QUAKE_WORKDIR="$HOME/quake-work"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
DATA="$QUAKE_WORKDIR/oaf/files/data"
python -m m4.panels "$DATA"
python -m m4.registration "$DATA"
python -m m4.transfer
N=$(python -c 'import json; print(json.load(open("results/m4/lock.json"))["rounds"])')
python -m m4.search "$N"
python -m m4.freeze
python -m m4.assess --data "$DATA"
python -m m4.diagnostics
python -m results.m4.sensitivity
python results/m4/figure.py
python -m m4.audit
python -m pytest -q m4 oaf stockman results/m4/test_check_autumn.py
```

For a check using the packaged predictions and stress labels, run
`python -m m4.assess` followed by `python -m m4.audit`.
For the optional sensitivity calculations, the previous refined base
forecasts must also be present. The assessment command verifies the
saved lock before scoring. Exact numerical
reproduction can depend on library and compiler versions. The lock records
the local recipe and inputs. It has no external timestamp.

## Applying the correction to new issues

Use the historical [issue schema](../results/oaf/issues.csv) without
the split column. Supply an as-issued weekly launch per mainshock, with
the nominal age from one through seven days, source records and index
clocks. Use the validated M3–M7 observation counts and original OAF
circle, depth and clock fields. Keep the official probabilities separate.
For a new forecast batch run the following with local trusted checkpoints.

```sh
python -m m4.forecast observations.csv predictions.csv --workers 4
```

The command requires a new output path and writes the input hash and
recipe hash. For external validation record the original release IDs and
hashes with the predictions before the target, use a new set of disjoint
mainshocks, and check all original target cells on a mature catalog.
The correction stays fixed until explicitly refitted. This is an offline
research command. It does not publish forecasts or schedule a service.

## Rechecking the two pending autumn forecasts

The optional [offline checker](../results/m4/check_autumn.py) reads the
original V5.24 cache. From the package root, use a separate output path.

```sh
python -m results.m4.check_autumn "$CACHE" autumn_active_scores.csv
```

For each active event in the [manifest](../results/m4/autumn_manifest.csv),
the original directory should contain EVENT.json, EVENT.targets, and
products/UPDATE/forecast.json and products/UPDATE/forecast_data.json.
EVENT is the event ID. UPDATE is the product update time in milliseconds.
The checker requires both active releases and their original forecast,
technical catalog and ComCat response hashes. Event detail metadata has
no original hash. The checker verifies the identifiers and publication
details against the frozen records. It writes aggregate results separately.

This exact replay has only been tested with synthetic records. The raw
cache was unavailable. A later ComCat download changes the response hash
even if the labels agree and would need a separately identified catalog
vintage. Neither that download nor a new model fit is part of this checker.
