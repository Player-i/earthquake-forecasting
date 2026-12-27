# V5.38 · Persistent activity narrowed the deficit on active weeks

[Protocol and model](https://github.com/Player-i/earthquake-forecasting/commit/12ba61109551055dbea7616eb3bcfa66876f87c3)
· [Product lock](https://github.com/Player-i/earthquake-forecasting/commit/000067863b48811b035e64d9625ff24f8dc00be4)
· [Paired results](summary.csv)

**Retain V5.29 as the internal reference.** On 133 day-19 weekly
forecasts, adding a persistent component gained 1.43% in geometric
probability over V5.29, with a paired 95% interval spanning parity.
Against USGS the gain was 10.07%. The improvement came from quiet
weeks. Among 13 weeks with M3+ activity the deficit against USGS
fell from 7.48 to 3.80 nats. Only six weeks contained M4+ activity.
The candidate failed the preregistered advancement criteria.

| Comparison | Maximum magnitude class per week (paired 95%) | M3+ | M4+ |
|---|---:|---:|---:|
| V5.38 / USGS | 1.101 (1.034–1.172) | 1.067 | 0.997 |
| V5.38 / V5.29 | 1.014 (0.993–1.041) | 1.014 | 1.015 |
| V5.38 / V5.36 | 0.993 (0.969–1.018) | 0.993 | 1.011 |
| V5.38 / prior floor only | 0.999 (0.997–1.002) | 0.999 | 0.999 |
| V5.38 / half-USGS blend | 1.031 (1.000–1.060) | 1.006 | 0.998 |

The USGS mean log score was −0.34795. A perfect model would score zero,
limiting the ratio to 1.416×. The continuous 2.37× result against ETAS
is a different score. Joint Brier fell from 0.1723 to 0.1127 versus
USGS and from 0.1133 versus V5.29. Dropping one group at a time gave
1.084–1.116× over USGS. The 75 earlier weeks scored 1.137× and the
58 in 2026 scored 1.055× (0.956–1.157). These intervals are pointwise.
The M4+ ratio versus USGS was 0.997 (0.967–1.020).

The full model failed to improve on a simpler control that adds a
small persistent rate with no attribution of past reports to it.
A useful next test is that control on independent early-issue sequences
with more M4+ activity. Preselect by issue age and data availability,
never by realized outcomes. Keep the same USGS comparator, test active
and quiet contributions and retain the overall proper score.

## Verification and limits

All 135 product pairs downloaded. Two were indexed after the start and
excluded. Minimum eligible lead was 15.423 seconds. The scoring inputs
come from the release itself. The [model](../../forecast_v538/model.py)
integrates a constant and a decaying rate, summing over possible
assignments of pre-cutoff events. Independent numerical quadrature
matched all 266 probabilities within 5e-14. The scorer matched archived
labels against the exact spatial and temporal recount. The weekly
categories are below M3, M3 to below M4, and M4+. No weights fitted on
assessments. These windows are disjoint from earlier scored windows in
space-time but reuse mainshocks. Catalog revisions, sparse hits and
unmeasured delivery latency limit operational conclusions. Keep the
day-ten results separate. Neither model is the continuous ensemble.

## Reproduce

Follow [V5.23](../v5.23/README.md#reproduce) through setting data. Use
Python 3.12, NumPy 2, pandas, SciPy, curl and pytest. Run from the root.

~~~bash
work=$(mktemp -d)
python -m forecast_v538.cohort "$data" "$work/d19.csv"
python -m forecast_v523.fetch "$work/d19.csv" "$work/meta" "$work/idx19.csv"
python -m forecast_v523.download "$work/d19.csv" "$work/raw" "$work/digest19.csv"
python -m forecast_v538.replay "$data" "$work" verify
python -m forecast_v538.audit "$work"
python -m pytest -q forecast_v538
~~~
