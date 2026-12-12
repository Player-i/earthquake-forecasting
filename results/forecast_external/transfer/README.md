# V5.10 in Southern California during 2026

**The median change in likelihood per report was +34.87% from January
through November and +33.94% for November alone.** Each comparison uses
the strongest of the six ETAS alternatives for that full window and
magnitude threshold. The three thresholds overlap. The November reports
also contribute to the longer window.

| 2026 window | Threshold | Reports | Best ETAS | V5.10 / best | Second calibration stream |
|---|---|---:|---|---:|---:|
| January–November | M2.0 | 1,108 | Adaptive with count updates | 1.4479× | 1.4483× |
| January–November | M2.5 | 432 | Adaptive with count updates | 1.3487× | 1.3490× |
| January–November | M3.0 | 169 | Adaptive with count updates | 1.2442× | 1.2430× |
| November | M2.0 | 149 | Published parameters | 1.4095× | 1.4097× |
| November | M2.5 | 67 | Regional | 1.3394× | 1.3425× |
| November | M3.0 | 32 | Adaptive | 1.2843× | 1.2806× |

Each ratio is the exponential of the difference in joint time and location
log likelihood divided by the number of reports. Values above one favor
V5.10. Expected counts across the whole region and scoring period enter
the score. A single month gives too few time blocks for a reliable interval.

We used the [frozen comparison plan](../../../forecast_external/PROTOCOL.md)
and continued the [2020–25 experiment](../../v5.10/comparison/README.md).
The 2026 scores use the December 12 [SCEDC snapshot](https://github.com/SCEDC/SCEDC-catalogs/blob/a76218b6a65c40e682ef8eeee6795613cc9358a6/SCEC_DC/2026.catalog).
Revised reports enter at origin time. The 2025 reference catalog also
includes revisions through January 31, 2026. This was a retrospective
calculation. A separate [release study](../../v5.4/RELEASES.md) used parts
of January through October 2026. We found no earlier evaluation targeting
November in this project. The data were already available when we froze
the comparison.

## Reproduction

Follow the [V5.9 setup](../../v5.9/REPRODUCE.md) for the environment and
pinned EarthquakeNPP checkout. Run from the repository root.

```bash
python -m pytest -q forecast_external/test_transfer.py
out=$(mktemp -d)
python -m forecast_external.transfer --archive "$out/annual" --output "$out/results"
```

The tests check the saved results offline. The full command reconstructs
training from the original pre-2014 inputs and fetches seven pinned annual
catalogs if absent. Append `--tasks SCEDC_30` for the smallest run.
We reused locally retained V5.4 fits, training features and learned trees.
The test compares their calibration offsets with the previous run.
Numerical reductions and thread counts can change an independently refitted
tree. No 2026 target is used to fit the underlying models.

The three updated ETAS baselines use their own integrated expected counts.
The two V5.10 paths use separate exposure samples for the rate correction.
Both use the same assessment sample. Conditional Monte Carlo standard
errors for the main January–November scores were 0.0132, 0.0218, 0.0320
nats per report in increasing threshold order. These describe integration
noise alone. They do not measure variation across different catalogs.

[All comparisons](summary.csv) · [Block scores and updates](blocks.csv) ·
[Inputs, checksums and diagnostics](manifest.json)

Catalog credit goes to the [Southern California Earthquake Data Center](https://doi.org/10.7909/C3WD3xH1)
and [Southern California Seismic Network](https://doi.org/10.7914/SN/CI).

## How much does numerical integration matter?

A second calculation kept the forecasts, fitted trees, update path, observed
event rewards and six reference scores fixed. It changed the assessment
integration seed to 875321 and doubled the draws to ten per expected event.
The median advantage was **39.99%** for January–November and **40.37%** in
November alone. The winning model stayed the same on every task. The
estimated margin moved by five to six percentage points. Use the original
precommitted estimate as primary and avoid treating two decimals as precision.
This is separate from the second calibration stream in the table above.

A fresh single-thread refit from the pinned sources on M3.0 reproduced the
original gain ratios to within 3.2e−11 and the changed integration run to
within 4e−12. This is a second computation in the same environment.

See the [integration sensitivity](assessment.csv). Recreate it with

```bash
python -m forecast_external.assessment --archive "$out/annual"
```
