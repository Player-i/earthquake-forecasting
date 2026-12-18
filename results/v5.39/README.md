# V5.39 · Background floor falls short of advancement

[Protocol](../../forecast_v539/PROTOCOL.md) · [Release lock](https://github.com/Player-i/earthquake-forecasting/commit/59258c6106bec4a415d4b03a557188767e87556f) · [Full ledger](summary.csv)

One of the 127 issues was indexed too late. The remaining 126
included 11 active weeks. The floor recovered 3.53 nats on those weeks
relative to V5.29 but lost 7.72 nats there to USGS. Both joint intervals
crossed parity. The M4 point estimate against USGS fell below one.
Retain V5.29. The next test should address the active-week deficit.

| Reference | Weekly gain (paired 95%) | Adjusted lower bound | M3+ gain | M4+ gain |
|---|---:|---:|---:|---:|
| usgs | 1.024 (0.952–1.091) | 0.937 | 1.016 | 0.994 |
| nested | 1.019 (0.995–1.049) | 0.993 | 1.018 | 1.013 |
| persistent | 0.996 (0.982–1.004) | 0.976 | 0.996 | 1.001 |
| adaptive | 1.029 (0.996–1.067) | 0.988 | 1.028 | 1.010 |
| half | 0.995 (0.950–1.032) | 0.940 | 0.989 | 0.995 |

The day-28 panel contains 126 decisions in 126 overlap groups.
11 weeks reached M3 and 3 reached M4. Versus issued USGS,
weeks with M3+ contributed -7.72 nats and the remainder
10.73. Joint Brier was 0.139 versus 0.163.
Dropping each group in turn gave 1.014–1.045×.
The perfect-forecast ceiling was 1.389×. Earlier and 2026
gains versus USGS were 1.023 (0.914–1.119) and
1.026 (0.934–1.113). Subgroups are exploratory.

Each ratio is the geometric mean probability ratio for the observed
maximum category in the original week, including quiet weeks. The
adjusted column uses the lower endpoint of a 98.3333% paired interval
for the three reserved trials. The controls are V5.29 (nested),
V5.38 (persistent), V5.36 (adaptive) and a half-USGS blend (half).
These are new weeks on previously studied mainshocks with revised
verification labels. Indexing by forecast start does not prove real-time
delivery. No claims about the original continuous ensemble or live safety.

## Reproduce

Follow the [V5.23 archive steps](../v5.23/README.md#reproduce) through
setting data. Use Python 3.12, NumPy 2, pandas, curl and pytest. From
the repository root run

~~~bash
work=$(mktemp -d)
python -m forecast_v539.cohort "$data" 28 "$work/picks.csv"
python -m forecast_v523.fetch "$work/picks.csv" "$work/meta" "$work/valid28.csv"
python -m forecast_v523.download "$work/picks.csv" "$work/raw" "$work/digest.csv"
python -m forecast_v539.replay "$data" "$work" verify
python -m pytest -q forecast_v539
~~~
