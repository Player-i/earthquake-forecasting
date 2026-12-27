# Deep-STPP and six ETAS controls on Southern California M3.0

**V5.10 ranked first among the nine forecasts in each window.** The
strongest rival in 2020–2025 and January–November 2026 was adaptive ETAS
with count updates. V5.10 gained **33.23%** and **24.42%**, respectively.
In November alone, adaptive ETAS without updates was strongest among
the eight rivals and V5.10 gained 28.43%.

The comparison covers 1,050 reports in 2020–2025 and 169 reports
in January–November 2026. The final column isolates the 32 November reports.
Each ratio compares V5.10 to the listed rival on exactly the same reports.
A value of 1.0× is a tie. The table shows likelihood ratios per report.

| Rival | 2020–25 | 95% interval using 180-day groups | Jan–Nov 2026 | Nov 2026 |
|---|---:|---:|---:|---:|
| Adaptive-background ETAS | 1.398× | 1.309–1.504× | 1.261× | 1.284× |
| Adaptive ETAS with count updates | 1.332× | 1.243–1.421× | 1.244× | 1.356× |
| Regional ETAS | 1.697× | 1.602–1.804× | 1.485× | 1.315× |
| Regional ETAS with count updates | 1.634× | 1.547–1.727× | 1.502× | 1.401× |
| EarthquakeNPP ETAS transfer | 1.677× | 1.582–1.782× | 1.485× | 1.326× |
| EarthquakeNPP ETAS transfer with count updates | 1.634× | 1.544–1.729× | 1.507× | 1.404× |
| Deep-STPP | 11.956× | 9.656–14.547× | 29.971× | 15.196× |
| Deep-STPP with count updates | 11.414× | 9.160–13.875× | 25.876× | 16.953× |

Validation loss fluctuated substantially. The minimum was
−6.855 in normalized units at epoch **33** of 100,
and the maximum was 711.993 at epoch 99.
We retained the minimum-loss checkpoint. A single training run cannot
establish the best achievable performance of this architecture.

The independent numerical integration check agreed with the analytic
scorer to within 1.3e−11 nats in every block for the raw and
count-adjusted versions of Deep-STPP.
See the [full table](summary.csv) for the total log scores, the second
V5.10 calibration stream and the 30-day intervals.

## What this comparison measures

The [fixed plan](../../../forecast_external/PROTOCOL.md) selected one M3.0
task and one initialization of the [EarthquakeNPP Deep-STPP model](https://github.com/ss15859/AutoSTPP/tree/25aec04f9f9ce38c852a310970a7181e09701462).
We used the pinned neural network, forward loss and SCEDC configuration
with a CPU training driver. We replaced the Lightning training loop and logger,
GPU execution, upstream coordinate offsets and coordinate projection.
The score here measures the transferred architecture under the common
observation rules. The published paper's scores used different inputs.

The upstream [Deep-STPP data script](https://github.com/ss15859/AutoSTPP/blob/25aec04f9f9ce38c852a310970a7181e09701462/src/experiment/create_dataset.py)
applies the threshold to the catalog's raw magnitudes. The common catalog
here follows the benchmark ETAS rule of rounding to tenths before filtering.
This changes which earthquakes enter both the fit and the history.

| M3.0 rule | 1985–2004 | 2005–2013 | 2014–2019 |
|---|---:|---:|---:|
| Raw cutoff | 6,815 | 3,135 | 1,896 |
| Common rounded cutoff | 7,698 | 3,456 | 2,063 |

The [original score file](https://github.com/ss15859/EarthquakeNPP/blob/26d18048e1ca8ff2b02c7016b993de48ed0760f5/Experiments/out_metrics.csv)
also contains duplicated rows. The 86 AutoInt and Deep-STPP entries represent
43 distinct rows across 42 task, model and seed combinations. Two different
Deep-STPP rows share seed 1553 for SCEDC M3.0. This comparison uses our new
fit and one common catalog throughout.

We trained on 7,698 reports from 1985–2004, selected the checkpoint using
3,456 reports from 2005–2013 and retained 2014–2019 as history. Training
and validation windows each received a 20-report warmup. Deep-STPP learns
from times and locations only. It uses the last 20 reports and 20 learned
background points. ETAS and V5.10 also use prior magnitudes and longer
histories. V5.10 used the pre-2014 period, including the validation years,
to fit its final learners. Its design was informed by earlier development
on these retrospective catalogs. The comparison matches scored reports,
observation windows, reporting cells and available histories. It does not
equalize feature sets, effective training sizes or development effort.

The training loss uses point densities and the original model's whole-plane
integral. To prepare scores we transformed longitude, latitude and elapsed
days to training ranges. We computed the probability mass of each diagonal
Gaussian in the observed 0.001° cell clipped to the regional rectangle.
The regional exposure uses Gaussian CDFs over that rectangle and the exact
integral of each exponential time kernel. We split the time integral at
each report and each period boundary, including the final time after the
last event. A report enters the history only after being scored.

The second Deep-STPP row in each window uses the project's online count
adjustment. Each block starts with the ratio of 200 plus earlier counts
to 200 plus earlier exposure, clipped to [0.6, 1.5]. We carried all
closed blocks into 2026, including the final two days of 2025. For each
comparison we exponentiated the full log likelihood difference divided
by the report count. Ratios above one favor V5.10. The best rival row
selects one fixed model per window, then repeats that choice in each
bootstrap replicate. Its 95% ranges use 2,000 paired draws with seed 1
and the 30-day or 180-day groups, including the final partial group.
No interval is assigned to the short 2026 windows.

The annual SCEDC snapshots are revised reports treated as available at
origin time. Only one neural seed was run and the intervals omit retraining,
retrospective model selection, integration noise in V5.10 and real reporting
delays. November is contained in the January–November panel. This test
cannot establish a global or operational ranking.

## Reproduction

Run from the repository root. For the offline summary, NumPy and SciPy
suffice. The regression tests additionally need pytest.

```bash
hist=results/v5.10/comparison/blocks.csv
later=results/forecast_external/transfer/blocks.csv
python -m forecast_external.deep_report results/forecast_external/deep "$hist" "$later" --check
python -m pytest -q forecast_external/test_deep.py
```

For an end-to-end neural run, first use the project environment and the
[EarthquakeNPP checkout](../../v5.4/REPRODUCE.md#earthquakenpp).
Keep that environment active to export the common catalogs.
The [historical comparison](../../v5.10/comparison/README.md) and
[2026 transfer](../transfer/README.md) explain how to regenerate the
ETAS and V5.10 ledgers used above.

```bash
out=$(mktemp -d)
python -m forecast_external.deep_prepare "$QUAKE_WORKDIR" "$out/train.npz"
python -m forecast_external.deep_prepare "$QUAKE_WORKDIR" "$out/panel.npz" --archive "$out/annual"
python - "$QUAKE_WORKDIR/.cache/forecast_v4/npp_bench/repo" "$out/panel.npz" <<'PYCODE'
import sys
from pathlib import Path
import numpy as np
import pandas as pd
root = Path(sys.argv[1])
d = pd.read_csv(root/'Datasets/SCEDC/SCEDC_catalog.csv')
dates = pd.to_datetime(d.time[d.magnitude >= 3.], format='mixed').sort_values()
print(np.diff(dates.searchsorted(pd.to_datetime(['1985','2005','2014','2020']))))
with np.load(sys.argv[2]) as f:
    print(np.diff(np.searchsorted(f['t'], [1461., 8766., 12053., 14244.])))
m = pd.read_csv(root/'Experiments/out_metrics.csv')
r = m[m.model.isin(['autoint', 'deep'])]
print(len(r), len(r.drop_duplicates()), len(r.drop_duplicates(['dataset','model','seed'])))
PYCODE
git clone https://github.com/ss15859/AutoSTPP.git "$out/src"
git -C "$out/src" checkout --detach 25aec04f9f9ce38c852a310970a7181e09701462
python3.12 -m venv "$out/torch"
py="$out/torch/bin/python"
"$py" -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
"$py" -m pip install numpy==2.3.5 scipy==1.17.0 pyyaml==6.0.3
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$py" -m forecast_external.deep "$out/train.npz" "$out/src" "$out/training"
"$py" -m forecast_external.deep_assess "$out/panel.npz" "$out/src" "$out/training" "$out/deep"
"$py" -m forecast_external.deep_check "$out/panel.npz" "$out/src" "$out/training" "$out/deep/blocks.csv"
"$py" -m forecast_external.deep_report "$out/deep" "$hist" "$later"
```

The driver verifies SHA-256 digests of both upstream files before loading
the class and function definitions. It uses seed 1553, batches of 128,
Adam at 0.0003, gradient norm clipping at one and 100 epochs. StepLR scales
the learning rate by 0.2 after 50 epochs. The seed and deterministic CPU
operations limit variation. Other processors or software versions may
select different checkpoints. Compare the validation trajectory as well
as the final scores.

The check command decodes the selected network again, evaluates the
Gaussian density on a 4 × 4 grid of quadrature nodes per cell and
integrates temporal rates by a 32-point rule with subdivisions. It checks
every block, including zero-event intervals. It shares the fitted
checkpoint and catalog with the analytic scorer.

[All block scores](blocks.csv) · [Paired comparisons](summary.csv) ·
[Training history](training.json) · [Reproduction metadata](manifest.json)

Catalog credit goes to the [Southern California Earthquake Data Center](https://doi.org/10.7909/C3WD3xH1)
and [Southern California Seismic Network](https://doi.org/10.7914/SN/CI).
[Deep-STPP](https://arxiv.org/abs/2112.06351) source code is credited to
Zihao Zhou under the [MIT license](https://github.com/ss15859/AutoSTPP/blob/25aec04f9f9ce38c852a310970a7181e09701462/LICENSE).
