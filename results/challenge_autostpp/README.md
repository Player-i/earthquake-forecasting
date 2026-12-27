# Compact AutoSTPP on Southern California M3.0

These ratios compare V5.10 with a CPU-sized AutoSTPP fit under the
[fixed plan](../../challenge_autostpp/PROTOCOL.md). A ratio above 1 favors
V5.10. Each entry is the exponential of the difference in full point-process
log likelihood divided by the number of reports.

| Window | Reports | V5.10 / raw | V5.10 / updated | Stronger AutoSTPP variant |
|---|---:|---:|---:|---|
| 2020–25 | 1,050 | 4.5424× | 4.2192× | Count-adjusted |
| January–November 2026 | 169 | 4.2983× | 3.9439× | Count-adjusted |
| November 2026 | 32 | 2.9771× | 3.1324× | Raw |

For 2020–25 the paired 180-day block interval against the stronger
variant was **3.739–4.675×**. We followed the earlier Deep-STPP
resampling procedure with 2,000 draws, seed 1, selecting the stronger
whole-period variant again in each draw. This descriptive interval
excludes variation in initialization, catalog versions, model selection
and integration of V5.10. November is inside the 2026 window. There are
too few blocks in 2026 for comparable interval estimates.

## Scope

We used [Zhou and Yu's AutoSTPP](https://github.com/ss15859/AutoSTPP/tree/25aec04f9f9ce38c852a310970a7181e09701462)
as implemented for [EarthquakeNPP](https://github.com/ss15859/EarthquakeNPP/tree/26d18048e1ca8ff2b02c7016b993de48ed0760f5).
The CPU run reduced **10 products per side to 2 and width 128 to 32**.
It retained two tanh hidden layers, nonnegative weight projection, the
SCEDC learning-rate schedule and 20-event histories. The original network
uses a detached scalar for the event background term during training.
We preserved that gradient behavior. All results concern a single
compact fit, leaving the full-size model and its other seeds unranked.

The [common inputs](../forecast_external/deep/README.md) round magnitudes
to tenths before filtering and use longitude, latitude and elapsed days.
We trained on 7,698 events in 1985–2004 and selected epoch **98** of
100 by minimum 2005–2013 validation loss (-7.043908 in normalized units,
3,456 events). Reports from 2014–2019 supplied history. V5.10 also has
magnitude features and longer histories. Model development had already
used these catalogs. All models saw revised reports at origin time, so
these results are retrospective.

For each report, we integrated the intensity over its clipped 0.001°
cell using the networks' endpoint differences and temporal derivatives.
For the exposure term we integrated over the whole rectangle, splitting
at every report and block boundary and charging through the final
quiet interval. Each updated rate uses the ratio (200 + prior counts)
divided by (200 + prior exposure), clipped to [0.6, 1.5], with no reset
in January 2026. The V5.10 reference uses the existing paired block tables.

## Checks and reproduction

The vectorized formula and the pinned upstream model agreed at
initialization and the chosen checkpoint on 12 training windows, within
2.3e-16 in loss and 2.5e-13 in all 73 parameter-gradient
arrays. A second evaluation using the original cuboid functions at
the same weights agreed within 1.6e-07 nats per block and
7.2e-14 in integrated count across all 86 blocks. These are
implementation checks within the project.

From the repository root, check the archived [scores](blocks.csv),
[summary](summary.csv) and [digests](manifest.json) with NumPy and SciPy.

```bash
python -m challenge_autostpp.report --check
python -m pytest -q challenge_autostpp
```

For a full run prepare the main environment and EarthquakeNPP files as
in [the historical setup](../v5.9/REPRODUCE.md). The two export commands
use that environment. Use a separate Python 3.12 CPU environment for
neural scoring. The archived [weights](weights.json) use base64 encodings
of row-major little-endian float32 arrays.

```bash
out=$(mktemp -d)
python -m forecast_external.deep_prepare "$QUAKE_WORKDIR" "$out/train.npz"
python -m forecast_external.deep_prepare "$QUAKE_WORKDIR" "$out/panel.npz" --archive "$out/annual"
python3.12 -m venv "$out/torch"
py="$out/torch/bin/python"
"$py" -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
"$py" -m pip install numpy==2.3.5 scipy==1.17.0 pyyaml==6.0.3
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -m challenge_autostpp.score "$out/panel.npz" results/challenge_autostpp "$out/rescore"
"$py" -m challenge_autostpp.report "$out/rescore"
diff results/challenge_autostpp/summary.csv "$out/rescore/summary.csv"

# Refit, rescore and independently check the pinned implementation.
git clone https://github.com/ss15859/AutoSTPP.git "$out/src"
git -C "$out/src" checkout --detach 25aec04f9f9ce38c852a310970a7181e09701462
"$py" -m challenge_autostpp.check_source "$out/src" "$out/train.npz"
"$py" -m challenge_autostpp.train "$out/train.npz" "$out/fit"
"$py" -m challenge_autostpp.check_source "$out/src" "$out/train.npz" --checkpoint "$out/fit/best.pt"
"$py" -m challenge_autostpp.score "$out/panel.npz" "$out/fit" "$out/refit"
"$py" -m challenge_autostpp.report "$out/refit"
"$py" -m challenge_autostpp.check_score "$out/src" "$out/panel.npz" "$out/refit"
```

Floating-point differences may affect the last digits on other hardware
and the checkpoint selected during a refit. Compare the full [training
trajectory](training.json) and raw log scores. Credit goes to the
[Southern California Earthquake Data Center](https://doi.org/10.7909/C3WD3xH1),
the [Southern California Seismic Network](https://doi.org/10.7914/SN/CI)
and [AutoSTPP](https://github.com/ss15859/AutoSTPP/blob/25aec04f9f9ce38c852a310970a7181e09701462/LICENSE).
