# V5.15 · The 2025 freshness gain did not repeat in 2024

On 15 disjoint Southern California M≥3 weeks with 42 reports, the later
release reduced missing preceding-week IDs from 19 to 9 among 45 revised
records. The likelihood per target report nevertheless fell by 1.39%.
One week was quiet. The [protocol](../../forecast_v515/PROTOCOL.md)
was committed before examining either year's forecast scores.

| Matched comparison | Gain | Paired 95% interval |
|---|---:|---:|
| V5.10, later vs 24 hours earlier | 0.9861 | 0.9381–1.0703 |
| Second calibration stream | 0.9870 | 0.9394–1.0705 |
| Independent assessment | 0.9843 | 0.9333–1.0629 |
| Refitted adaptive ETAS, later vs earlier | 0.9827 | 0.9490–1.0271 |
| V5.10 freshness gain divided by ETAS freshness gain | 1.0034 | 0.9802–1.0456 |
| Later V5.10 vs fixed 0.95 | 0.9812 | 0.9601–1.0126 |
| Later V5.10 vs unscaled | 0.9778 | 0.9477–1.0232 |
| Later V5.10 vs best of eight ETAS entries | 0.8381 | 0.6544–1.1484 |

The later V5.10 arm expected 33.65 events, up from 32.75. Raw refitted
adaptive ETAS led at both cutoffs. No comparison in the table rules out
a tie. The [2025 point gain](../v5.14/) of 5.95% was concentrated in
December. Both years show little evidence that V5.10 exploits fresh
releases better than ETAS. The studies vary only the cutoff before
each week's start. They leave the effect of within-week updates open.

Gain is exp(total paired integrated log-score difference / reports).
Both arms use the same half-open windows and reporting cells. Two-week
resamples may miss longer sequence dependence, and there are only
four issue months. Commit timestamps approximate publication time.
These are retrospective comparisons with shared code and prior model
development on overlapping catalogs. Neither a prospective evaluation
nor a worldwide ranking follows.

All 31 public files passed the archive checks. Independent arithmetic
reproduced all 13 [comparisons](summary.csv) to within 2.2e−11.
See [weekly scores](weeks.csv), [ablations](ablations.csv), [fit
boundaries](run.json) and [checksums](checksums.json).

## Reproduce

Run the first two commands offline. For a full replay use the
[V5.14 environment](../v5.14/) with pinned requirements. The 2024
runner independently rebuilds the shared pre-2014 models, fits additional
ETAS bases through 2023 and recomputes feedback from 2020–23 only.

```bash
python -m forecast_v515.report
python -m pytest -q forecast_v513 forecast_v514 forecast_v515
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
python -m forecast_v515.run --archive "$out/archive" --output "$out/scores" --workers 5
python -m forecast_v515.report --folder "$out/scores" --write
python -m forecast_v515.report --folder "$out/scores"
python -m forecast_v515.verify_releases forecast_v515/manifest.csv "$out/archive"
```

The last command can use a local SCEDC-catalogs clone containing
history since September 8, 2024 via `--git /path/to/clone` to check
the Git blob IDs as well. Historical sources include [SCEDC](https://doi.org/10.7909/C3WD3xH1),
[SCSN](https://doi.org/10.7914/SN/CI) and [EarthquakeNPP](https://github.com/ss15859/EarthquakeNPP/tree/f2f69e17cbc979ddde2e6c0f06c1349ca2e401e9).
