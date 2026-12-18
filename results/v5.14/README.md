# V5.14 · A day of newer reports helped both models in the 2025 replay

The [prespecified test](../../forecast_v514/PROTOCOL.md) was inconclusive.
Across 47 seven-day Southern California M≥3 forecasts beginning February 2
through December 21, the later cutoff gave V5.10 **1.0595×** the likelihood
per report of its earlier cutoff. Its paired 95% range includes one.
The 107 reports included six in the December 14 issue. Eleven weeks were quiet.

| Later relative to 24 hours earlier | All 47 pairs | Paired 95% range | 46 intact pairs |
|---|---:|---:|---:|
| V5.10 | 1.0595 | 0.9830–1.2424 | 1.0619 |
| Second feedback stream | 1.0597 | 0.9833–1.2430 | 1.0620 |
| Independent assessment | 1.0507 | 0.9687–1.2356 | 1.0536 |
| Learned intensity × 0.95 | 1.0587 | 0.9813–1.2393 | 1.0611 |
| Unscaled learned intensity | 1.0583 | 0.9806–1.2388 | 1.0609 |
| Refitted adaptive ETAS | 1.0615 | 0.9765–1.2608 | 1.0640 |
| V5.10 gain divided by ETAS gain | 0.9982 | 0.9804–1.0145 | 0.9980 |

The later release reduced missing prior-week IDs from 25 to 11 among
107 revised input reports. At the later cutoff V5.10 scored **1.0250×**
the best of eight ETAS entries (refitted adaptive with count updates,
0.8311–1.2796), and **0.9886×** the matched fixed 0.95 control
(0.9566–1.0375). Neither comparison establishes superiority.

The predeclared omission of December reduced the freshness gain to
0.9904×. A subsequent inspection found that December 14 alone added
7.166 nats against 6.185 for all weeks combined. The count component
even changed sign under independent numerical assessment. Avoid generalizing
from that sequence or interpreting the count partition as a stable effect.

The February 21 file was truncated upstream. We used its complete published
lines only, per the [pre-score exception](../../forecast_v514/ARCHIVE.md).
Removing both February 23 arms left 106 targets and a primary range
of 0.9841–1.2296. Neither panel cleared the decision threshold.

## Interpretation and audit

Gain is exp(total paired integrated log-score difference / total reports).
The interaction row in [summary.csv](summary.csv) gives the ratio of gains.
Its expected counts refer to the two V5.10 arms. Its score differences
subtract the corresponding ETAS changes. The bootstrap preserves pairs
and adjacent weeks in two-week blocks. Longer dependencies, model selection
and fitting uncertainty remain. Publication times proxy availability.
Calendar 2025 overlaps prior continuous and daily studies. Historical
inputs were reconstructed with the September 2024 EarthquakeNPP vintage,
which differs from the later benchmark in 2019. This is a retrospective
replay of fixed model choices. The future V5.13 panel remains separate.

Independent checks matched all 94 [ledger rows](weeks.csv) to the source
archives and reproduced the 26 summary rows within 3.2e−11. See also
[ablations](ablations.csv), [fit boundaries](run.json) and [hashes](checksums.json).

## Reproduce

Offline checks need NumPy, pandas and pytest. From the repository root run

```bash
python -m forecast_v514.report
python -m pytest -q forecast_v514
```

For fresh training and scoring use Linux, GCC, Python 3.13.5 and the
repository requirements. The runner verifies and caches public catalogs
in the chosen archive. A single worker uses less memory.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
python -m forecast_v514.run --archive "$out/archive" --output "$out/scores" --workers 5
python -m forecast_v514.report --folder "$out/scores" --write
python -m forecast_v514.report --folder "$out/scores"
```

For the optional GitHub history audit, populate all 52 pairs including
the five dates excluded by design before checking the release chain.

```bash
python - "$out/archive" <<'PY'
import csv, sys
from pathlib import Path
from forecast_v514.run import snapshot, SCHEDULE
with SCHEDULE.open() as source:
    for row in csv.DictReader(source):
        for prefix in ("", "early_"):
            snapshot(Path(sys.argv[1]), row[prefix+"commit"], row[prefix+"sha256"])
PY
python -m forecast_v514.verify_releases forecast_v514/manifest.csv "$out/archive"
```

Data from [EarthquakeNPP](https://github.com/ss15859/EarthquakeNPP/tree/f2f69e17cbc979ddde2e6c0f06c1349ca2e401e9),
[SCEDC](https://doi.org/10.7909/C3WD3xH1) and [SCSN](https://doi.org/10.7914/SN/CI).
