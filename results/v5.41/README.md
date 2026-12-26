# V5.41 · Evidence weighting helps overall but misses the M4 criterion

[Protocol](../../forecast_v541/PROTOCOL.md) · [Release lock](https://github.com/Player-i/earthquake-forecasting/commit/416f9cb5304d01675b94b3393c0a389ac37db4aa) · [Full ledger](summary.csv)

All 118 issues qualified. The point estimate rose 2.48% relative to
V5.29 and both active-week totals were positive, but uncertainty
against V5.29 included parity. The M4 ratio against USGS fell to 0.986.
The 2026 joint ratio against USGS was only 1.007. V5.38 scored 1.073×
on this same sample, an exploratory comparison. No promotion. The next
transfer should isolate the M4 fraction on the separate autumn panel.
The floor and pulse controls are V5.39 and V5.40 respectively.

| Reference | Weekly gain (paired 95%) | Adjusted lower bound | M3+ gain | M4+ gain |
|---|---:|---:|---:|---:|
| usgs | 1.068 (1.012–1.120) | 1.001 | 1.048 | 0.986 |
| nested | 1.025 (0.998–1.061) | 0.993 | 1.024 | 1.013 |
| persistent | 0.995 (0.982–1.005) | 0.979 | 0.995 | 0.995 |
| adaptive | 1.008 (0.996–1.022) | 0.995 | 1.008 | 1.005 |
| half | 1.033 (0.997–1.070) | 0.989 | 1.017 | 0.991 |
| floor | 1.008 (0.986–1.037) | 0.982 | 1.007 | 1.002 |
| pulse | 1.017 (0.991–1.048) | 0.987 | 1.016 | 1.003 |

The day-56 panel contains 118 decisions in 118 overlap groups.
8 weeks reached M3 and 4 reached M4. Versus issued USGS,
weeks with M3+ contributed 0.10 nats and the remainder
7.62. Joint Brier was 0.088 versus 0.129.
Dropping each group in turn gave 1.055–1.087×.
The perfect-forecast ceiling was 1.329×. Earlier and 2026
gains versus USGS were 1.115 (1.062–1.182) and
1.007 (0.909–1.080). Subgroups are exploratory.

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
python -m forecast_v539.cohort "$data" 56 "$work/picks.csv"
python -m forecast_v523.fetch "$work/picks.csv" "$work/meta" "$work/valid56.csv"
python -m forecast_v523.download "$work/picks.csv" "$work/raw" "$work/digest.csv"
python -m forecast_v541.replay "$data" "$work" verify
python -m pytest -q forecast_v541
~~~
