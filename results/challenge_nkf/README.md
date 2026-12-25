# The ST-NKF architecture on Southern California M3.0

V5.10 outscored all three fits of this adapted neural model in both
nonoverlapping periods. Its per-report likelihood ratio against the
validation-selected fit with count updates was **1.903× in 2020–25**
and **1.534× in January–November 2026**. These are geometric likelihood
ratios. They do not measure how many earthquakes would receive advance
warning.

| Challenger using seed 2 | 2020–25, 1,050 reports | 95% interval, 180-day groups | Jan–Nov 2026, 169 reports | Nov 2026, 32 reports |
|---|---:|---:|---:|---:|
| Adapted ST-NKF | 1.979× | 1.816–2.145× | 1.534× | 1.326× |
| With count updates | 1.903× | 1.737–2.070× | 1.534× | 1.415× |

[All 18 comparisons](summary.csv) include the second V5.10 calibration
stream and the other initializations. November is part of the preceding
column. The intervals use 2,000 paired resamples of six-block groups,
including the final partial group, with seed 1. They condition on all
fitted models and the chosen records. We assign no interval to either
short 2026 window.

## What was matched

The [protocol](../../challenge_nkf/PROTOCOL.md) fixed the challenger after
the original [Deep-STPP results](../forecast_external/deep/README.md)
were known and before this fit was scored. All models face the same
revised SCEDC M3.0 reports, cell boundaries, dates and quiet periods.
V5.10's development used some of the underlying catalogs and results.
This exercise measures a retrospective regional comparison.

The CPU implementation follows the kernel architecture in
[Zhan et al.](https://doi.org/10.1029/2025JH001110) and the equations in
[their source](https://github.com/zhancx-edu/NeuralKernelFunction/tree/febc15aefc316cf128ea217bbd60321c88fbaab1).
The authors' TensorFlow driver, weights, raw thresholds, coordinate
jitter and published evaluation differ. A comparison against the authors'
original run would require matching those conventions. This fit gives
evidence about one implementation under a common observation model.
It cannot support a worldwide ranking.

## How we fit the challenger

The history contains the last 1,142 earlier reports including their
magnitudes. The common unjittered catalog has 1,272 auxiliary reports.
We retained the authors' original history cap, so 130 of those reports
precede the first input. Each of the three networks has five tanh
hidden layers of width 32. The radial and temporal functions have
no biases and use a tanh output. Magnitude productivity uses biases
and a softplus output. We project weights onto the nonnegative orthant
after each Adam update.

We used an equirectangular plane centered in scale at 34.5° N, a
6,371 km Earth radius and training-only maxima for normalization.
We fitted 7,698 reports in 1985–2004, selected on 3,456 reports in
2005–2013 and used 2014–19 as history. The fitting objective uses
point densities with a 25 m radius floor for coincident sites.
Times and radii use the nearest of 2,048 positive log-grid points
in normalized units plus a separate zero. Training uses the model's
whole-plane trigger convention. The total compensator is summed by
source, from the last earlier report through the final report. Each
minibatch of 128 carries this full average charge and the sampled
log rates. The initial background is the mean training rate per area.
An EM step updates it at the end of each epoch before validation.
The 0.005 learning rate is fixed. We cap training at 60 epochs and stop
after 20 epochs without a lower validation loss.

| Seed | Epochs run | Selected epoch | Validation loss per report |
|---|---:|---:|---:|
| 1 | 49 | 29 | 7.947536 |
| **2** | **59** | **39** | **7.943432** |
| 3 | 51 | 31 | 7.943820 |

The minimum validation loss determined the primary seed.
A fresh export and refit of seed 2 on the same machine reproduced every
validation loss and the exact selected checkpoint hash. The
[training log](training.json) stores each epoch as epoch number,
training loss, validation loss and updated background rate. The checkpoints for
[seed 1](weights1.json), [seed 2](weights2.json) and [seed 3](weights3.json)
contain base64-encoded little-endian float32 arrays with SHA-256 digests.
The decoder checks each fixed array shape and uses no executable model
serialization.

## How the regional score works

Let H and F be the learned temporal and radial cumulative functions.
A source contributes its productivity multiplied by H′ at its age and
by F′(r)/(2πr) at distance r. These monotone functions can saturate
below one. We retain their learned scales in both the event rates and
the assessment integrals. The count adjustment is the ratio of 200 plus
all previous counts to 200 plus all previous regional exposures, clipped
to [0.6, 1.5]. It carries through the final two days of 2025 into 2026.

The NumPy scorer evaluates derivatives in float64 with dense interpolation.
It integrates over each clipped 0.001° cell. For nearby centers and for
regional exposure it integrates the flux of F(r)(x,y)/(2πr²) across
rectangle edges. This avoids a singular density evaluation at a repeated
location. Distant cells use product Gauss quadrature. Each source remains
active until the 1,142nd following report. Its temporal charge is the
difference in H between its endpoints inside the active part of the block.
The background is charged for every day, including the final quiet tail.

Doubling both quadrature orders and interpolation resolution changed
each raw and adjusted block log score by at most 0.00000325 nats.
This measures numerical sensitivity for these fixed fits. It excludes
uncertainty in the training approximation and in V5.10. A separate
replay from the three numeric checkpoints with Python 3.13 and NumPy
2.5.3 recovered all 258 block rows within 1e-8 nats.

## Reproduce

From the repository root, run the first check with NumPy and SciPy.
It verifies all three checkpoints, the winning epoch and seed, count
paths, 258 seed-block rows and 18 paired comparisons. The tests also
check the radial integration against Gaussian rectangle probabilities
and the time charge against an independent interval sum.

```bash
python -m challenge_nkf.report --check
python -m pytest -q challenge_nkf
```

For a replay from source catalogs use the
[project environment and pinned EarthquakeNPP checkout](../v5.4/REPRODUCE.md#earthquakenpp).
Set QUAKE_WORKDIR as shown there. The export downloads the annual SCEDC
files into the archive directory or reuses matching files already there.
It verifies input digests. The replay checks the panel digest, then
reconstructs and compares every block with tolerance 1e-8.

```bash
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m challenge_nkf.prepare "$QUAKE_WORKDIR" "$out/archive" "$out/panel.npz"
python -m challenge_nkf.replay "$out/panel.npz"
```

To retrain, use the same panel in the separate CPU environment below.
Hardware and BLAS differences may change optimization and the winning
checkpoint. Compare the full validation trajectories as well as the
selected seed.

```bash
python3.12 -m venv "$out/torch"
py="$out/torch/bin/python"
"$py" -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
"$py" -m pip install numpy==2.3.5 scipy==1.17.0
"$py" -m challenge_nkf.train "$out/panel.npz" "$out/fits"
"$py" -m challenge_nkf.score "$out/panel.npz" "$out/fits" "$out/scored"
"$py" -m challenge_nkf.report "$out/scored"
"$py" -m challenge_nkf.report "$out/scored" --check
```

[Selected-seed blocks](blocks.csv) · [All seeds](all_seeds.csv) ·
[Checksums and numerical sensitivity](manifest.json) ·
[SCEDC catalog credit](https://doi.org/10.7909/C3WD3xH1)
