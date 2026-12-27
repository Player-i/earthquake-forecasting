# V5.40 · Recent activity pulse adds quiet-week error

[Protocol](../../forecast_v540/PROTOCOL.md) · [Release lock](https://github.com/Player-i/earthquake-forecasting/commit/dd897ce3d40b7479fc251f328cd9d69f6cb148c0) · [Full ledger](summary.csv)

One of 123 issues was late. The candidate beat USGS overall,
but fell below V5.29 and below the same forecast with the pulse
removed (floor, V5.39). Compared with the floor, the added pulse
lost 0.005 nats on active weeks. The small positive active-week
contribution against USGS cannot be attributed to the pulse.
V5.38 scored 1.093× versus USGS here, an exploratory result.
Retain V5.29 and test whether a persistent component can adapt
without imposing additional risk on every sequence.

| Reference | Weekly gain (paired 95%) | Adjusted lower bound | M3+ gain | M4+ gain |
|---|---:|---:|---:|---:|
| usgs | 1.069 (1.034–1.108) | 1.026 | 1.065 | 1.009 |
| nested | 0.990 (0.977–1.003) | 0.974 | 0.991 | 0.996 |
| persistent | 0.978 (0.955–0.996) | 0.949 | 0.978 | 1.001 |
| adaptive | 0.993 (0.961–1.033) | 0.955 | 0.993 | 0.998 |
| half | 1.024 (1.004–1.044) | 1.000 | 1.022 | 1.003 |
| floor | 0.990 (0.979–0.998) | 0.976 | 0.990 | 0.999 |

The day-42 panel contains 122 decisions in 121 overlap groups.
10 weeks reached M3 and 1 reached M4. Versus issued USGS,
weeks with M3+ contributed 0.60 nats and the remainder
7.60. Joint Brier was 0.102 versus 0.127.
Dropping each group in turn gave 1.062–1.075×.
The perfect-forecast ceiling was 1.301×. Earlier and 2026
gains versus USGS were 1.088 (1.047–1.130) and
1.046 (0.984–1.118). Subgroups are exploratory.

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
python -m forecast_v539.cohort "$data" 42 "$work/picks.csv"
python -m forecast_v523.fetch "$work/picks.csv" "$work/meta" "$work/valid42.csv"
python -m forecast_v523.download "$work/picks.csv" "$work/raw" "$work/digest.csv"
python -m forecast_v540.replay "$data" "$work" verify
python -m pytest -q forecast_v540
~~~
