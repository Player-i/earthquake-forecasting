# Matched earthquake forecasts

The [comparison report](../results/stockman/README.md) covers the five
SCEDC experiments. [PROTOCOL.md](PROTOCOL.md) records the split and
selection rules. The experiment uses the project's V3 model and its
`etasfast` ETH ETAS implementation. It needs no private forecast archive.

## Verify saved scores

From the repository root with NumPy and pandas installed, run

```sh
python -m stockman.audit
```

This checks the inputs recorded when the initial comparison was sealed,
the 30 validation decisions and the paired likelihood scores, including
a second implementation of both block intervals. It checks arithmetic
and file identity. To reproduce fitted forecasts, run the workflow below.

## Refit and score

Use a fresh copy of the repository or the accompanying source archive.
The workflow writes the outputs in `results/stockman`. Set up Python 3.13
with [the project dependencies](../requirements.txt) and Linux with GCC,
OpenMP and curl. The run uses four worker processes and a separate data
folder outside the checkout. The original machine had 4 CPU cores and
16 GiB of memory.

```sh
export QUAKE_WORKDIR="$HOME/quake-work"
bash stockman/run.sh
```

The catalog and fit modules use the EarthquakeNPP checkout under
`$QUAKE_WORKDIR/.cache/forecast_v4/npp_bench/repo` if available. Missing
inputs are downloaded from pinned GitHub revisions and checked against
SHA-256 digests. The annual SCEDC input files, temporary query matrices
and fitted Python models stay in `$QUAKE_WORKDIR/stockman`. Compiler, vector
math and library differences can change some tree splits. Compare numerical
results as well as the recorded settings.

## Methods

* [Catalog](catalog.py) inverts the pinned release's location offsets,
  restores millisecond times, and uses the SCEDC region, magnitude rounding
  and published time boundaries. Historical input starts at raw M2.00.
  The previous earthquake must have a strictly earlier origin time.
  Location queries use identical 0.001° reporting cells for data and
  controls. A reported M3+ threshold is inclusive after rounding.
* [ETAS](fit.py) fits all kernel parameters separately for each input
  cutoff through 2004 for validation and through 2013 for assessment.
  For each target, the model estimates the fraction of fitting events
  reaching that magnitude. This fraction multiplies the cell intensity,
  regional rate and integrated count. A separate [calibration](calibrate.py)
  optimizes the target likelihood with nonnegative amplitudes for a uniform
  background, a map built from 1981–84 earthquakes and triggering from
  parents above and below the target. The kernel shapes come from the
  same ETAS fit. This is a sensitivity analysis of the reference model.
* [Queries](panel.py) integrate ETAS over clipped cells using two Gauss
  nodes per axis. Training uses four controls per expected M3+ earthquake.
  M4+ training keeps the same controls but removes M3-only targets and
  uses M4-specific exposure weights. Validation uses 16 controls per
  expected M3+ event. Assessment averages two independent streams at the
  same density. Each scoring stream takes at least 12 draws per block.
  Each block's weights sum to its integrated regional exposure, including
  quiet blocks and the final partial block.
* [V3 correction](model.py) fits one classifier for each combination of
  input cutoff and target. A classifier distinguishes targets from ETAS
  controls and predicts the multiplicative rate correction. The starting
  intensity uses the project's medium tree with a 10% ETAS contribution.
  This recipe is a new fit. The [search](climb.py) combines intensities
  using a single weight per round shared across tasks. Some proposals
  add [neighborhood and activity features](extra.py), others change the
  current forecast's calibration. Candidate selection never reads score
  values from the assessment windows.
* [Assessment](assess.py) uses one frozen recipe across all windows.
  Joint score equals summed log cell rates at target reports less expected
  target counts over all time and space. Temporal score replaces the cell
  rates with regional rates. For the learner, 48 conditional spatial samples
  per target and a two-half jackknife estimate the log regional correction.
  Spatial score is joint minus temporal. Numerical noise in this decomposition
  does not affect the joint score. As in the project scorer, regional trigger
  fractions and control draws use local planar spatial approximations.
* [Comparisons](summary.py) exponentiate differences in joint score per
  target. A value of one means equal scores. The 95% intervals resample
  paired circular runs of two or six adjacent 30-day blocks 10,000 times,
  retaining quiet periods. Intervals are descriptive and pointwise. They
  omit model selection, refitting and catalog revision uncertainty.

## Inputs and attribution

[EarthquakeNPP](https://github.com/ss15859/EarthquakeNPP/tree/26d18048e1ca8ff2b02c7016b993de48ed0760f5)
provides SCEDC data, experiment configurations and boundaries. The
[Southern California Earthquake Data Center](https://doi.org/10.7909/C3WD3xH1)
and [Southern California Seismic Network](https://doi.org/10.7914/SN/CI)
provide the [later catalog snapshots](https://github.com/SCEDC/SCEDC-catalogs).
See [Stockman et al. (2023)](https://arxiv.org/abs/2301.09948) for the
fixed-target comparison idea and [EarthquakeNPP](https://arxiv.org/abs/2410.08226)
for the benchmark. This implementation evaluates joint time and reporting-cell
likelihood on its own matched forecasts. Published scores from different
integration rules are not directly comparable.
