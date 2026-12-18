# V5.51: local trend did not improve the daily forecast

[Protocol](../../forecast_v551/PROTOCOL.md) · [Release lock](https://github.com/Player-i/earthquake-forecasting/commit/80cf1f23f0ad9be3defa4d2ca5eca985ed9ee33e) · [Full scores](summary.csv)

The rising/falling/flat local-rate mixture gained 1.058× versus
issued USGS daily forecasts. It was effectively tied with V5.47
and V5.29. It failed the preregistered three-reference rule.
Preserve V5.47 and V5.29 as controls.

| Reference | Joint ratio (paired 95%) | 98.333% lower endpoint |
|---|---:|---:|
| usgs | 1.0575 (1.0340–1.0840) | 1.0300 |
| half | 1.0261 (1.0167–1.0368) | 1.0149 |
| always_local | 0.9995 (0.9968–1.0009) | 0.9955 |
| always_trend | 0.9993 (0.9945–1.0018) | 0.9922 |
| falling | 1.0010 (0.9985–1.0058) | 0.9985 |
| gate | 1.0016 (0.9982–1.0084) | 0.9982 |
| mixture | 1.0003 (0.9996–1.0017) | 0.9996 |
| nested | 1.0016 (0.9982–1.0084) | 0.9981 |
| persistent | 0.9997 (0.9982–1.0006) | 0.9975 |
| rising | 0.9994 (0.9946–1.0020) | 0.9924 |
| ungated | 1.0005 (0.9993–1.0026) | 0.9993 |
| v547 | 1.0003 (0.9996–1.0017) | 0.9996 |

All 135 candidate issue pairs matched metadata and technical catalogs.
119 reached the five-minute deadline and 16 had shorter pre-start leads.
The primary sample contains six M3+ windows, including one M4+.
USGS joint Brier was 0.06569 compared with 0.04345. Quiet windows
supplied 6.641 of 6.656 log nats gained. The observed M4 point
gain against V5.47 was 0.999878. The theoretical perfect-classifier
ceiling was 1.168× against USGS on this fixed daily endpoint, so
1.3× could not be attained there. These results cannot be compared
numerically to the older monthly or per-event ratios. Verification
labels use revised catalogs and familiar sequences, with no claim
of live or independent external validation.

## Reproduce

Use the V5.23 [pinned archive](../v5.23/README.md#reproduce), NumPy,
pandas, SciPy, pytest and curl, Python 3.12. Run from repo root.

~~~bash
work=$(mktemp -d)
python -m forecast_v551.cohort "$data" "$work/screen.csv"
cmp "$work/screen.csv" results/v5.51/screen.csv
python -m forecast_v523.fetch "$work/screen.csv" "$work/meta" "$work/idx51.csv"
python -m forecast_v523.download "$work/screen.csv" "$work/raw" "$work/digest51.csv"
python -m forecast_v551.study "$data" "$work" verify
python -m pytest -q forecast_v551
~~~
