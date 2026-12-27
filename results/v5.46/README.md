# V5.46 · The stronger completeness correction hurt the M4 score

[Protocol](../../forecast_v546/PROTOCOL.md) · [Release lock](https://github.com/Player-i/earthquake-forecasting/commit/7f638a5adb08e3bf54cb2163ee9fdf77fdae486c) · [Full ledger](summary.csv)

Against the unchanged monthly V5.38 process, the M4 adjustment
gained 0.095 nats on two hit windows and lost 0.563 on the rest.
Its binary M4 ratio was 0.994 (95% 0.990–0.998). The joint score
did not establish a gain over USGS or V5.29. Retain the original
V5.29 fraction for the next experiment and keep V5.29 as anchor.

Both applies the correction to both rates. Slope denotes V5.45.
The gate and ungated controls are the duration-matched V5.43 and
V5.41. The minimum index lead was 15.949 seconds.

| Reference | Joint gain (paired 95%) | Adjusted lower bound | M3+ gain | M4+ gain |
|---|---:|---:|---:|---:|
| usgs | 1.011 (0.887–1.120) | 0.852 | 1.001 | 0.995 |
| half | 0.966 (0.853–1.060) | 0.821 | 0.961 | 0.990 |
| both | 1.000 (0.999–1.002) | 0.999 | 1.000 | 1.002 |
| gate | 0.994 (0.968–1.028) | 0.965 | 0.993 | 0.994 |
| nested | 0.954 (0.836–1.058) | 0.806 | 0.954 | 0.986 |
| persistent | 0.999 (0.994–1.004) | 0.993 | 1.000 | 0.994 |
| slope | 0.948 (0.834–1.048) | 0.806 | 0.949 | 0.985 |
| ungated | 0.994 (0.983–1.009) | 0.981 | 0.994 | 0.993 |

The day-112 panel contains 76 30-day forecasts in 76 paired groups.
6 windows reached M3 and 2 reached M4. Versus issued USGS,
windows with M3+ contributed 0.04 nats and the remainder
0.77. Joint Brier was 0.194 versus 0.194.
Dropping each group in turn gave 0.991–1.059×.
The perfect-forecast ceiling was 1.463×. Earlier and 2026
gains versus USGS were 1.002 (0.814–1.178) and
1.025 (0.933–1.128). Subgroups are exploratory.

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
python -m forecast_v523.fetch "$work/picks112.csv" "$work/meta" "$work/idx112.csv"
python -m forecast_v523.download "$work/picks112.csv" "$work/raw" "$work/digest112.csv"
python -m forecast_v546.replay "$data" "$work" verify
python -m pytest -q forecast_v546
~~~
