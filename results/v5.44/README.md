# V5.44 · The background gate did not improve on V5.29

[Protocol](../../forecast_v544/PROTOCOL.md) · [Release lock](https://github.com/Player-i/earthquake-forecasting/commit/8200bed02842537447f562cbf021c2fdd90228bc) · [Full ledger](summary.csv)

The frozen V5.43 rule changed 23 of 123 M3 probabilities. It gained
0.124 nats on active weeks versus V5.29 but lost 1.228 on quiet weeks.
Its 95% interval against USGS excluded one. The adjusted interval
included one and the gain versus our own reference was below one.
The gate did not pass. Independent quadrature reproduced all 246
probabilities to within 2e-15. The shortest index lead was 26.11 seconds.

The gate used only the historical product. Earlier researchers on this
project had access to later updates on these sequences. This check at
35 days leaves the separate nine V5.43 tests at 48 hours sealed.
Previous denotes V5.41 without the gate. Adaptive denotes V5.36.

| Reference | Joint gain (paired 95%) | Adjusted lower bound | M3+ gain | M4+ gain |
|---|---:|---:|---:|---:|
| usgs | 1.071 (1.011–1.122) | 0.996 | 1.066 | 1.014 |
| nested | 0.991 (0.972–1.002) | 0.963 | 0.991 | 1.000 |
| persistent | 0.990 (0.963–1.012) | 0.956 | 0.990 | 1.003 |
| adaptive | 0.991 (0.977–1.002) | 0.973 | 0.991 | 1.001 |
| half | 1.021 (0.980–1.052) | 0.968 | 1.019 | 1.006 |
| previous | 0.993 (0.976–1.006) | 0.972 | 0.993 | 1.001 |

The day-35 panel contains 123 seven-day forecasts in 123 paired groups.
7 windows reached M3 and 1 reached M4. Versus issued USGS,
windows with M3+ contributed -1.63 nats and the remainder
10.06. Joint Brier was 0.071 versus 0.109.
Dropping each group in turn gave 1.062–1.092×.
The perfect-forecast ceiling was 1.274×. Earlier and 2026
gains versus USGS were 1.106 (1.051–1.157) and
1.025 (0.908–1.122). Subgroups are exploratory.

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
python -m forecast_v523.fetch "$work/picks35.csv" "$work/meta" "$work/idx35.csv"
python -m forecast_v523.download "$work/picks35.csv" "$work/raw" "$work/digest35.csv"
python -m forecast_v544.replay "$data" "$work" verify
python -m pytest -q forecast_v544
~~~
