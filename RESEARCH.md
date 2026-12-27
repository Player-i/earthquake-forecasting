# Research and replication guide

This repository contains retrospective research. Use main for development. Published scores, protocols and negative results explain the history of each experiment. Read the specific protocol before comparing metrics or selecting a new evaluation period.

## Finding the studies

| Question | Entry points |
|---|---|
| How does the correction compare with ETAS on the same prior reports? | [Stockman-style study](stockman/README.md) and [seven official configurations](results/seven/README.md) |
| Do revised-catalog gains transfer to frozen weekly forecasts? | [Matched V5.10](results/v5.10/comparison/README.md), [stronger rival](results/challenge_recent/README.md), [weekly replication](results/v5.12/README.md) |
| How do forecasts compare with issued USGS probabilities? | [Acquisition](acquisition/), [OAF](oaf/README.md), [M4](m4/README.md), [binary M4](m4binary/README.md), [chronological checks](chron/README.md), [independent checks](independent/README.md), [training weeks](training_week/PROTOCOL.md), [cross-field study](crossfield/README.md) |
| How do location, detection and seismic context affect transfer? | [Global benchmark](globalbench/README.md), [mechanics](mechanics/README.md), [escalation](escalation/README.md), [renewal](renewal/README.md), [regional](regional/README.md) |
| Do early sequences escalate to larger events? | [Adaptive](adaptive/README.md), [Frontier](frontier/README.md), [ranking](ranking/README.md), [Switch](switch/README.md), [Limits](limits/README.md), [Pulse](pulse/README.md), [Cascade](cascade/README.md) |
| Which results need further data? | [Quiet weeks](results/v5.67/README.md), [catalog sensitivity](results/v5.73/README.md), [original daily ETAS](results/v5.91/README.md), [New Zealand source definitions](results/v5.99/README.md) |

## Development checks

Use Python 3.13, GCC and OpenMP in a clean checkout with a new external data directory.

```sh
python -m pip install -r requirements-ci.txt
export QUAKE_ROOT="$PWD" QUAKE_WORKDIR="$(mktemp -d)"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
python tools/check_release.py
python -m pytest -q -rs
python -m cascade.portable audit
```

The CI requirements extend the exact dependency file pinned by V5.4. The tests use importlib to disambiguate repeated module names. Optional tests rely on locally provisioned data such as [OpenSHA resources](adaptive/RJ.md). The synthetic release tests can use pinned model parameters without the outcome archive. Production verification still checks its full original dependencies. The portable Cascade audit uses the compact historical development snapshot.

## Keep the assessments separate

The [closed assessment branch](https://github.com/Player-i/earthquake-forecasting/tree/evaluation/closed-results) is public and intended for isolated reproduction. Do not merge it into main. A separate branch controls routine file access, not confidentiality. Earlier public commits still contain historical files. For a development-only copy use a shallow single-branch clone. For replay use a separate full clone and work directory.

```sh
git clone --depth 1 --single-branch --branch main https://github.com/Player-i/earthquake-forecasting.git quake-dev
git clone --branch evaluation/closed-results --single-branch https://github.com/Player-i/earthquake-forecasting.git quake-replay
```

[The assessment inventory](release/closed.sha256) pins the 434 files restored in the replay checkout, including 29 previously published files. The archive restores the GeoNet extract, original event-level ledgers, processed historical assessment releases, labels and scoring reports at the paths expected by their readers. Aggregate results and earlier study documentation remain on main. The [local-only inventory](release/local-only.txt) lists 53 rebuildable files omitted from both releases, including unredacted evaluation intermediates and inputs excluded from the original development distributions. Consult the source attribution and acquisition instructions for each study. Checksums in individual ZIP release instructions refer to those ZIPs.

Run the replay instructions in CLOSED_ASSESSMENT.md on the assessment branch. The seven-configuration and OAF studies pin the NPP implementation from [339a3d6](https://github.com/Player-i/earthquake-forecasting/commit/339a3d6fe458f6d45d6b8ef67f70c8e7d0edc047). V5 pins a later implementation. The replay script restores the appropriate versions in a temporary directory, verifies the historical locks and leaves the source checkout intact.

Use only development inputs for model selection. Keep fitted transforms, eligibility rules, issue clocks, test reservations and prediction locks fixed before acquiring outcomes. Treat already scored periods as closed. Exclude overlapping windows and check catalog revisions before defining another independent test. Repository separation alone cannot eliminate overfitting.

## Attribution

Third-party data retain their own terms. See the [GeoNet attribution](challenge_transfer/DATA.md), [PB2002 attribution and ODC-By terms](globalbench/README.md), [GEM Foundation grid-derived fields and CC BY-NC-SA 3.0 terms](mechanics/README.md), [EarthquakeNPP license](seven/EarthquakeNPP-LICENSE.txt) and [regional acquisition notes](cascade/sources/). The repository code license does not supersede those terms.
