# V5.49 · Weekly transfer cleared USGS but did not clear V5.29

[Protocol](../../forecast_v549/PROTOCOL.md) · [Release lock](https://github.com/Player-i/earthquake-forecasting/commit/23e32f25dfeaba4a26c5bc1e3b4606cf02252290) · [All scores](summary.csv)

The V5.47 rule used 14 days of recent history for a seven-day
forecast issued at age 49 days. On 108 releases with at least five
minutes from public indexing to start, the observed category received
**1.102× the issued USGS probability** on geometric average.
The paired interval against the V5.29 anchor included parity.
The prespecified two-reference criterion failed. Keep V5.29 as anchor.

| Reference | Joint ratio (paired 95%) | 98.333% lower endpoint | M3+ ratio | M4+ ratio |
|---|---:|---:|---:|---:|
| usgs | 1.102 (1.062–1.151) | 1.054 | 1.092 | 1.022 |
| half | 1.052 (1.024–1.091) | 1.021 | 1.047 | 1.018 |
| adaptive | 0.999 (0.986–1.019) | 0.983 | 0.999 | 1.007 |
| always_local | 1.002 (0.994–1.007) | 0.992 | 1.002 | 1.000 |
| gate | 1.002 (0.991–1.022) | 0.990 | 1.001 | 1.008 |
| nested | 1.014 (0.990–1.055) | 0.988 | 1.013 | 1.014 |
| persistent | 1.003 (0.990–1.014) | 0.986 | 1.002 | 1.006 |
| slope | 1.014 (0.990–1.055) | 0.988 | 1.013 | 1.014 |
| split | 1.000 (0.990–1.006) | 0.986 | 1.002 | 1.004 |
| ungated | 1.002 (0.991–1.017) | 0.988 | 1.001 | 1.006 |

The three categories are below M3, M3 to below M4, and M4+ within the
original reporting circle, depth range and week. Eight weeks reached
M3, three reached M4. The joint Brier score was 0.0744 versus 0.1136
for USGS. Of 10.448 nats gained, quiet weeks contributed 7.877 and
active weeks contributed 2.571. Leave-one-group-out ratios ranged from
1.089 to 1.106 against USGS. Even a perfect classifier would score
only 1.276× here. This endpoint differs from the continuous per-event
likelihood ratio.

The shortest primary lead was 309.229 seconds. The secondary analysis
included 13 additional pre-start releases with shorter leads, giving
1.096× (95% 1.059–1.139) against USGS. All 121 releases passed the
independent quadrature check and the verification recount. The primary
intervals resample 108 groups. The catalog includes revisions. These
new weeks reuse familiar mainshocks. Some later histories were known
during research, although forecasts used only the issued catalog.
Public indexing does not prove that a live system could deliver in time.

Adaptive is V5.36, nested V5.29 and always_local the V5.48 rule.
See [V5.47](../v5.47/README.md) for the other controls. The small
differences among alternative background models and the few active weeks
argue for testing another sequence before making further changes.

## Reproduce

Use [the pinned V5.23 archive](../v5.23/README.md#reproduce) through
setting data, Python 3.12, NumPy 2, SciPy, pandas, pytest and curl.

~~~bash
work=$(mktemp -d)
python -m forecast_v549.cohort "$data" "$work/picks49.csv"
python -m forecast_v523.fetch "$work/picks49.csv" "$work/meta" "$work/idx49.csv"
python -m forecast_v523.download "$work/picks49.csv" "$work/raw" "$work/digest49.csv"
python -m forecast_v549.replay "$data" "$work" verify
python -m pytest -q forecast_v549
~~~
