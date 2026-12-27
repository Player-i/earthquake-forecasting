# Binary M4+ research workflow

[Results](../results/m4binary/README.md) · [Protocol](PROTOCOL.md) · [External comparison](EXTERNAL.md)

## Quick check without training

From the package root, run `python -m m4binary.audit` with standard Python.
It checks the binary lock, previous historical hashes, agents, the first
threshold crossing and the inactive forecasts. It independently calculates
the historical gain using the original event indicators and issued USGS
probabilities.

## Reproduce the development run

Use Python 3.13 with the repository requirements in a separate working copy.
The package contains historical predictions, controls, verification, forecast
inputs and the previous study. The archive and training checkpoints are
unnecessary for the following reproduction.

```sh
export QUAKE_ROOT="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m m4binary.search 25
python -m m4binary.lock
python -m m4binary.evaluate
python -m m4binary.forward
python -m m4binary.trajectory
python results/m4binary/figure.py
python -m m4binary.reservations
python -m m4binary.audit
python -m pytest -q m4binary m4 oaf stockman results/m4/test_check_autumn.py
```

The previous workflow's `selected4` is the starting M4+ probability. The
first model used magnitude, reported completeness and the mix of aftershocks
in a forward logistic offset, followed by the prior 29 changes. Here each
new proposal supplies a log-odds increment. We clip it to ±3, test 0.25,
0.50, 0.75 and 1 times that increment, and select on the paired M4+ log
score of all active historical forecasts. The old conditional chance of an
M3-only week given no M4+ stays fixed. The scoring interval is [0.000001,
0.999999] for both models. The new lock verifies the previous recipe's
hash, proposal files, weights and historical output. Identical numerical
replay may depend on library versions.

The per-step replay omits one overlapping group from weight selection at
a time while keeping the original probabilities. The additional forward
script also repeats this check after refitting the original calibration
without that group. It separately selects weights at each issue from only
then-mature outcomes, retaining the original model when no prior outcome
is eligible. Neither test develops a new proposal library from scratch.

## Recover data when available

For archive checks, follow the [earlier setup](../oaf/README.md) to obtain
the pinned V5.23 archive. Set DATA to its files/data directory.

```sh
python -m m4binary.coverage "$DATA"
```

The reservations file is built from copies of release manifests at
research revision `036ca0b552a45c4dedbe0774b14c1ec6b448d29f`. These copies
are embedded in the package. No target responses from those studies are
required.

For the previously frozen **two autumn issues only**, a separate check
can use a later catalog vintage. Provide the two complete FDSN GeoJSON
files named `aka2026ukynnb.targets` and `ci41572064.targets`. The original
query parameters and maturity rules are validated against response
metadata. The output directory must be new.

```sh
python -m m4binary.refresh "$DATA" autumn-new --targets "$DIRECTORY"
```

Omitting `--targets "$DIRECTORY"` requests the same two responses directly
from USGS on a network with access to earthquake.usgs.gov. The code
uses original issued probabilities and excludes archived verification
columns. The result is for the original round-29 model only. For a copy
of the original V5.24 raw cache, use the [exact replay](../m4/README.md).
No current autumn scores are included. The new retrieval and scoring code
was tested with synthetic responses. The live request was blocked.

For genuinely new issues, see the [separate two-stage workflow](EXTERNAL.md).
It needs the trusted local SCEDC transfer checkpoints and verified release
exports. It was tested on synthetic records. There is no automatic
monitoring, publication or recurring data collection.
