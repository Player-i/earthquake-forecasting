# Aotearoa New Zealand · GeoNet M4.0 and above

**V5.10 ranked first against four ETAS configurations** for 2,414
earthquake reports in 2016–2025. Adaptive-background ETAS without online
count adjustment was the strongest competitor across the ten years.
The difference was 692.93 nats, or 0.2870 nats per report. Exponentiating
the latter gives **1.3325×**, a **33.25% gain in geometric mean likelihood**
under this regional scoring rule.

The [protocol](../../challenge_transfer/PROTOCOL.md) was
[frozen before fitting](https://github.com/Player-i/earthquake-forecasting/commit/9978d0033d5d7f9eb257f536fc7a0726a8806086).
The experiment tests transfer of the recipe after local fitting. These
results apply to the selected New Zealand rectangle, time period, cutoff
and competitor set. They give no worldwide ranking or percentage of
earthquakes predicted correctly.

| Alternative | V5.10 likelihood ratio | 95% interval, 180-day groups | Second calibration |
|---|---:|---:|---:|
| Regional ETAS | 1.5047× | 1.431–1.560× | 1.5128× |
| Regional ETAS with count adjustment | 1.5375× | 1.459–1.596× | 1.5457× |
| Adaptive ETAS | 1.3325× | 1.280–1.407× | 1.3396× |
| Adaptive ETAS with count adjustment | 1.3343× | 1.283–1.386× | 1.3415× |
| Best fixed rival selected again on each draw | **1.3325×** | **1.275–1.385×** | **1.3396×** |

The last row uses the highest total log score among the four alternatives
in each draw. The interval with 30-day groups is 1.282–1.381×. Both use
2,000 paired draws with replacement and seed 1. The 180-day analysis has
21 groups including a partial tail. These are descriptive intervals
conditional on the catalog, fitted models and integration draws. They omit
uncertainty from refitting, catalog revisions and model development.

## What was scored

We used the [GeoNet Aotearoa New Zealand Earthquake Catalogue](https://doi.org/10.21420/0S8P-TZ38).
The [data note](../../challenge_transfer/DATA.md) documents the source,
licence, extract, preprocessing and two checksums. GeoNet reports at all
depths inside the box from 164° to 180° E and 48° to 34° S qualified if the
event type was earthquake and the preferred magnitude was at least 4.0
before rounding. The test covers the preferred reports at their origin times.
Their true first publication times and historical updates are unavailable
in this extract. Magnitude types change over time and include ML, Mw, M
and MLv. The benchmark treats the reported magnitude as a common mark and
uses only horizontal locations. It makes no claim of catalog completeness.

The 1,935 reports in 2000–2004 supply history. We fitted the two ETAS
models and all V5 learners on 3,257 reports in 2005–2015 with the project’s
frozen SCEDC M3.0 choices and the local M4.0 cutoff. The SCEDC identifier
selects the stored hyperparameters and 0.001° cell width only. No California
observations enter these fits. The ETAS library retains its default area
calculation for inversion. Regional scoring uses the 6,378.1 km sphere.
All methods use the same observed cells and strictly earlier reports.
The log score sums log cell rates and deducts integrated regional intensity.

We scored 121 full 30-day periods and one 23-day tail. Each online count
multiplier starts at one, then uses (200 + earlier counts) divided by
(200 + earlier exposure), clipped to [0.6, 1.5]. V5 estimates calibration
exposure with separate draws after each complete block. The secondary
calibration path changes those seeds only. Log scores are continuous-time
likelihoods with all within-period updates. Fixed-horizon daily forecasts
would require separate tests.

## Checks and limitations

* Two single-thread fits produced identical [block ledgers](blocks.csv) on
  the same machine. A separate standard-library verifier reconstructs the
  counts, scale paths, score arithmetic and point ratios from the extract
  and ledgers. Independent researchers have yet to replicate these fits.
* Increasing the cell quadrature order on 128 evenly spaced reports
  changed individual log rates by at most 4.52 × 10⁻⁷ nats for adaptive ETAS
  and 5.07 × 10⁻⁹ nats for regional ETAS. The [manifest](manifest.json)
  records both fits, integration details and the software versions.
* The primary test uses 13,044 assessment controls with seed 104. Its
  estimated Monte Carlo standard error is 0.01354 nats per report.
  A post-hoc [denser integration](assessment.csv) used 52,177 controls
  with seed 1204, reproducing the event factors and holding both count
  paths fixed. Ratios against the strongest competitor were 1.3506× and
  1.3546× for the two calibration paths. The precommitted result remains
  1.3325×.
* One 30-day block contained 469 of the 2,414 reports. In a post-hoc
  sensitivity test we dropped each 180-day group in turn and reselected
  the strongest fixed competitor. The remaining gain ranged from 1.3171×
  to 1.3441×. This changes the scored observations while keeping the
  forecasts and their history fixed.

## Reproduce from the project root

The first command needs only the Python standard library. It checks
the recorded hashes and reconstructs all 122 blocks of the primary analysis.

```bash
python -m challenge_transfer.verify
```

For a fresh run, use Linux with GCC, OpenMP, Python 3.13 and the pinned
project dependencies. No external catalog downloads are required. The
tests recompute the bootstrap [summary](summary.csv), exercise data
filtering and reject altered block statistics.

```bash
python3.13 -m venv /tmp/geonet-v510
source /tmp/geonet-v510/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q challenge_transfer
out=$(mktemp -d)
python -m challenge_transfer.run --output "$out/primary"
python -m challenge_transfer.verify "$out/primary"
python -m challenge_transfer.assessment --folder "$out/primary" --output "$out/assessment.csv"
diff -u results/challenge_transfer/summary.csv "$out/primary/summary.csv"
```

Processor, compiler and library changes may cause floating-point drift
or change a fitted tree split. Compare the scores and calibration paths
as well as the ranking.

We thank New Zealand GeoNet and its sponsors NHC, Earth Sciences NZ,
LINZ, NEMA and MBIE for the catalog. Data © Earth Sciences New Zealand,
[CC BY 3.0 NZ](https://creativecommons.org/licenses/by/3.0/nz/).
