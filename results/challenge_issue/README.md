# Seven-day forecasts with Southern California histories frozen at issue

**V5.10 lost this transfer to refitted adaptive ETAS.** Across 38
seven-day windows with 107 reports, including six quiet weeks, its
likelihood per report was **0.738×** the strongest fixed competitor's,
a 26.23% deficit. The 95% descriptive issue-month bootstrap range was
0.566–1.051×. Omitting one issue month at a time gave 0.694–0.919×.
The secondary V5.10 update stream yielded 0.733×. The interval
includes a tie, and these are nine months of retrospective data.

| Frozen rate forecast | Expected reports | Joint log score in nats | V5.10 / rival |
|---|---:|---:|---:|
| V5.10 transfer | 77.61 | −1,726.48 | 1.000× |
| Refitted adaptive ETAS | 95.99 | −1,693.92 | 0.738× |
| Refitted adaptive ETAS with count updates | 93.29 | −1,694.32 | 0.740× |
| Adaptive ETAS | 102.79 | −1,704.71 | 0.816× |
| Adaptive ETAS with count updates | 78.25 | −1,709.45 | 0.853× |
| Refitted regional ETAS | 82.35 | −1,747.38 | 1.216× |
| Refitted regional ETAS with count updates | 81.75 | −1,747.69 | 1.219× |
| Regional ETAS | 85.00 | −1,752.71 | 1.278× |
| Regional ETAS with count updates | 66.71 | −1,760.46 | 1.374× |

The 32.55-nat deficit against raw refitted adaptive ETAS splits into
1.71 nats for weekly counts and 30.85 nats for the distribution of
times and locations conditional on those counts. This split uses the
weekly Poisson count term, *n* log *M* − *M*, where *M* is the forecast
exposure. The shared factorial constant cancels. For the May issues
alone, 35 observations account for 26.83 nats of the deficit. The week
beginning May 10 had 16 reports and cost 19.26 nats relative to that
competitor. These concentrations were identified after scoring.

The V5.10 assessment used 10,880 integration points. Its conditional
Monte Carlo standard error was 0.0071 nats per report. The deficit was
0.3042 nats per report. All observed cell integrals changed by less
than 0.000014 nats when raising the quadrature order.

## How the task changes

The [fixed plan](../../challenge_issue/PROTOCOL.md) uses [38 Sunday
issues](../../forecast_v54/confirmation.csv) from February 1 through
October 25, 2026. Every issue is 00:00 UTC. There was no suitable
snapshot for April 19. Each seven-day window includes 168 hours and
ends just before the following Sunday. Quiet weeks carry their full
exposure penalty.

For the [continuous benchmark](../challenge_rolling/README.md), a revised
report joins the history immediately at its origin time. Here we freeze the
history at the actual pre-issue SCEDC commit, roughly 1–25 hours before
each Sunday. All four ETAS models and both V5.10 calibration paths share
that history. They produce deterministic Poisson rates. Existing sources
and time-dependent features age during the week. None of the models sees
new reports, simulates additional parents or forecasts the full branching
process. This tests a transfer of the rates to a different horizon.

The common M3.0 reporting rule uses the SCEDC local-earthquake filter,
raw M2.0 floor and rounding to the nearest tenth under the benchmark
convention. The rectangle spans 32–37° N and 122–114° W. All forecasts
integrate over the same clipped 0.001° cells. Event times and positions
from the December 12 reference are used only as scoring queries.
The code verifies that none of the target IDs appeared in that issue's
snapshot. It checks that all origins used in the current-year history
precede the commit.

The historical fits use pre-2014 inputs. The [refitted ETAS](../challenge_rolling/README.md)
entries additionally use data through 2025. The latest historical annual
reference was available on January 31, 2026. The original pre-2020
SCEDC catalog, polygon and configuration are unchanged between the
[January 30 and July EarthquakeNPP revisions](https://github.com/ss15859/EarthquakeNPP/compare/8d70bcb11cb096e5e5f1cd02ae4d9593842a4cc5...26d18048e1ca8ff2b02c7016b993de48ed0760f5).
The experiment uses the later code and benchmark packaging. The current
revision of the model was developed with access to prior results for this
period. Commit dates are proxies for catalog availability. No forecasts in
this experiment were issued prospectively.

Each issue reconstructs the completed 30-day updates from that snapshot,
counting only blocks closed by commit time. The historical models first
rebuild 2020–25 updates, including the final two days. Refitted ETAS
starts at unity in January 2026. Each online factor is the ratio of 200
plus previous counts to 200 plus previous unscaled exposure, clipped to
[0.6, 1.5] and fixed for the week. The primary and secondary V5.10 paths
use separate past-only draws for calibration. The assessment samples use
128 controls per expected regional event and a separate seed for each
issue. ETAS uses the regional exposure directly.

## What was available a week earlier?

For the seven days **preceding** each Sunday, we matched the available
and revised catalogs by report ID after applying the same eligibility
rules to each. The following totals concern input histories. They are
distinct from the targets in the seven days **after** issue.

| Cutoff | Present at issue | Revised | Same ID | Same ID, time, coordinates and rounded magnitude | Missing from eligible issue set |
|---|---:|---:|---:|---:|---:|
| M2.0 | 757 | 829 | 742 | 702 | 87 |
| M2.5 | 281 | 307 | 279 | 264 | 28 |
| M3.0 | 101 | 111 | 100 | 94 | 11 |

Seven of the eleven missing M3.0 reports had revised origins before the
commit. Missing reports can reflect delayed entry, changed classifications
or changes in magnitude, location or origin time that cross a filter.
The cutoffs overlap. See the [per-issue audit](revisions.csv) and
[threshold totals](report_changes.csv).

## Reproduction

From the repository root, check [the weekly scores](weeks.csv),
[paired results](summary.csv), [historical state and fit](fit.json)
and [checksums](manifest.json) offline with Python, NumPy and pandas.
The tests also need pytest.

```bash
python -m challenge_issue.report
python -m pytest -q challenge_issue
```

For an end-to-end replay use the [pinned environment and EarthquakeNPP
inputs](../v5.4/REPRODUCE.md#earthquakenpp). The script retrieves and
verifies missing SCEDC files. The fitting and scoring commands do not
read the published score tables.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
python -m challenge_issue.run --archive "$out/annual" --output "$out/weekly"
python -m challenge_issue.report --folder "$out/weekly" --write
python -m challenge_issue.report --folder "$out/weekly"
```

The summary uses exp(total paired log-score difference / total reports).
The strongest rival is a single fixed forecast across the full period.
Intervals use 2,000 paired issue-month draws with seed 1, reselecting the
best fixed rival on every draw. Nine issue months provide limited
precision. These intervals omit training and model selection uncertainty.
The deletion check omits one entire issue month in turn and repeats the
comparison. The conditional Monte Carlo standard error covers only the
numerical assessment of the learned intensity correction.

Catalogs are from the [Southern California Earthquake Data Center](https://doi.org/10.7909/C3WD3xH1)
and [Southern California Seismic Network](https://doi.org/10.7914/SN/CI).
