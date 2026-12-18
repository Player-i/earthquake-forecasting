# V5.45 · Changing the late decay slope falls short

[Protocol](../../forecast_v545/PROTOCOL.md) · [Release lock](https://github.com/Player-i/earthquake-forecasting/commit/667612cf11d42f80e2d9401ffe5fa8c1685ecaad) · [Full ledger](summary.csv)

The monthly candidate fell below the duration-matched V5.29 and
lost to USGS on M4. The upper and lower intervals against both
primary references include parity. Removing the flat branch (no_flat)
cost active-window score. Gate and ungated denote the V5.43 and
V5.41 controls with their exposures extended to the same month.

The exploratory V5.38 persistent control was stronger on these same
windows at 1.136× versus USGS (95% 1.053–1.227) with +0.69 nats
from active windows. Its M4-only interval included parity. Use that
evidence to motivate a separate test on the day-112 reservation.
No promotion. All 96 products passed, with a minimum lead of 19.744 s.

| Reference | Joint gain (paired 95%) | Adjusted lower bound | M3+ gain | M4+ gain |
|---|---:|---:|---:|---:|
| usgs | 1.072 (0.954–1.190) | 0.929 | 1.028 | 0.974 |
| half | 0.998 (0.922–1.063) | 0.907 | 0.971 | 0.975 |
| gate | 0.992 (0.970–1.011) | 0.964 | 1.002 | 0.990 |
| nested | 0.997 (0.983–1.011) | 0.979 | 1.007 | 0.995 |
| no_flat | 1.017 (0.994–1.040) | 0.990 | 1.024 | 1.005 |
| persistent | 0.943 (0.886–0.997) | 0.870 | 0.955 | 0.963 |
| ungated | 0.958 (0.920–0.993) | 0.911 | 0.969 | 0.973 |

The day-70 panel contains 96 30-day forecasts in 96 paired groups.
17 windows reached M3 and 6 reached M4. Versus issued USGS,
windows with M3+ contributed -8.55 nats and the remainder
15.22. Joint Brier was 0.227 versus 0.294.
Dropping each group in turn gave 1.054–1.103×.
The perfect-forecast ceiling was 1.756×. Earlier and 2026
gains versus USGS were 0.992 (0.835–1.146) and
1.220 (1.104–1.382). Subgroups are exploratory.

Each ratio is the geometric mean probability ratio for the maximum
magnitude category in the original window, including quiet windows.
The adjusted column is the lower endpoint of a 98.3333% paired interval
for the three reserved trials. The same-duration controls include
V5.29 (nested), V5.38 (persistent), and a half-USGS blend (half).
Different windows reuse mainshocks. Do not pool them as independent
observations. Verification labels are from the revised archive.
Pre-start indexing is an availability assumption. This is an offline
test, separate from the continuous per-earthquake score.

## Reproduce

Use the [V5.23 pinned archive](../v5.23/README.md#reproduce) through
setting data, Python 3.12, NumPy 2, SciPy, pandas, pytest and curl.
From the repository root run

~~~bash
work=$(mktemp -d)
python -m forecast_v544.cohort "$data" "$work"
python -m forecast_v523.fetch "$work/picks70.csv" "$work/meta" "$work/idx70.csv"
python -m forecast_v523.download "$work/picks70.csv" "$work/raw" "$work/digest70.csv"
python -m forecast_v545.replay "$data" "$work" verify
python -m pytest -q forecast_v545
~~~
