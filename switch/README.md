# Testing aftershock triggering changes

This development archive contains the [study plan](PROTOCOL.md), [agent instructions](AGENT.md), eight independent proposals, the [step log](../results/switch/dev/rounds.csv), [development metrics](../results/switch/dev/metrics.csv), [frozen weights](../results/switch/dev/selection.json) and [example inputs](example). No assessment outcomes are needed to train the correction or issue forecasts. This is research software. It does not support public warnings.

## Rebuild the development inputs

Use a separate development directory. The setup, operating system, package and compiler requirements are the same as [the preceding study](../ranking/README.md). Follow the acquisition and development instructions for [the ten source populations](../frontier/README.md), which also refer to the earlier regional and adaptive releases. Obtain the two [OpenSHA parameter files](../adaptive/RJ.md) using their documented checksums. Python 3.13.5, pandas 3.0.5, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1, PyArrow 22.0.0 and GCC on Linux were used. Original mirrored source data are excluded. See the source-specific attribution and license notes. The historical model files are provided because the incumbent and the ETAS benchmarks depend on them.

After rebuilding the earlier development inputs through frontier.data, use these commands in the project root with QUAKE_ROOT and QUAKE_WORKDIR set as described in the earlier documentation. The switch development step calls only the ten pre-2017 sources. Local ETAS parameters and analog weights are provided. No Chinese or Philippine catalogs are needed for switch.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -c 'from ranking.data import development; development()'
python -B -c 'from switch.data import development; development()'
python -B -m switch.audit
python -B -m pytest -q -p no:cacheprovider switch ranking frontier adaptive regional escalation
python -B -m switch.predict switch/example/seeds.csv switch/example/catalog.csv output.csv
```

The command line needs a seed file and its source catalog. Follow the synthetic examples for the exact column names. Each seed needs a unique ID, UTC origin in milliseconds, km depth, magnitude, coordinates and region Iceland, Daily or Ryukyu. For each region supply all M≥2.95 reports from 730 days before the earliest seed through 48 hours after the latest seed. Use only revisions available by each issue. Check source completeness, chronology, eligibility and spatial separation before using the interface. The command filters each history to its issue time. Input catalog timestamps use integer UTC milliseconds. The tiny examples illustrate formatting only. Output columns p4, p5 and p6 give nested probabilities of one or more exceedances. A true below flag indicates a first crossing task. Other forecasts are for repeats. The prior columns represent the previous ten-source model, etas the matched ETAS calibration and bayes the offline Bayesian Reasenberg–Jones calculation. The command reports the observation cutoff and the inclusive start and exclusive end of the target week.

## Replication from scratch

Rebuilding the local fits and scoring from raw catalogs requires a separate assessment installation. Use the pinned [final JMA archive](../regional/sources/japan/README.md) from the regional study. Download the additional [daily JMA series](sources/DAILY.md) and [Icelandic SIL mirror](sources/iceland/README.md) with the following commands.

```sh
mkdir -p "$QUAKE_WORKDIR/switch/daily" "$QUAKE_WORKDIR/switch/iceland"
cp switch/sources/daily.py switch/sources/monthly.json "$QUAKE_WORKDIR/switch/daily/"
cp switch/sources/iceland/acquire.py "$QUAKE_WORKDIR/switch/iceland/"
python "$QUAKE_WORKDIR/switch/daily/daily.py"
python "$QUAKE_WORKDIR/switch/iceland/acquire.py"
python -B -m switch.data
```

For a fresh reproducibility run of the step selection, use an empty results/switch/dev directory in a separate copy before running switch.data. Then run switch.search proposals, switch.search plan, switch.search select and switch.audit with python -B -m in that order. Each valid proposal enters the search once. The network-exclusion check applies to the new correction only. The base components originally used overlapping development periods. The resulting diagnostics are for selection. They cannot demonstrate generalization. Numerical differences across platforms may change hashes.

To reproduce evaluation, keep the bundled selection in an unmodified research copy. After rebuilding development data, copy only results/switch/evaluation/overlap_geometry.csv from the assessment release to the same path. With python -B -m, run switch.evaluate forecast, switch.evaluate replay, switch.evaluate outcomes, switch.score, switch.project, switch.rank, switch.quotas, switch.secondary and switch.audit in order. No evaluation files may inform further selection. The separate evaluation archive has a shorter score-only verification procedure.
