# V5.47 · Recent activity improved late monthly forecasts

[Protocol](../../forecast_v547/PROTOCOL.md) · [Release lock](https://github.com/Player-i/earthquake-forecasting/commit/75c40fce6b71aeef7d259b610196517f4f18ac44) · [All scores](summary.csv)

The frozen model passed the exploratory criteria against both issued USGS
and the same-duration V5.29 anchor. It allows a steady component inferred
from the most recent 60 days alongside the decaying aftershock rate.
The candidate averaged these two hypotheses using the released history.
No assessment labels were used to calibrate parameters.

| Reference | Joint ratio (paired 95%) | 98.333% lower endpoint | M3+ ratio | M4+ ratio |
|---|---:|---:|---:|---:|
| usgs | 1.167 (1.073–1.285) | 1.056 | 1.151 | 1.007 |
| half | 1.103 (1.035–1.195) | 1.023 | 1.088 | 1.005 |
| always_local | 0.980 (0.957–0.999) | 0.951 | 0.980 | 0.994 |
| gate | 1.042 (0.992–1.104) | 0.983 | 1.042 | 1.006 |
| nested | 1.092 (1.018–1.192) | 1.007 | 1.091 | 1.021 |
| persistent | 0.995 (0.952–1.040) | 0.944 | 0.995 | 0.992 |
| slope | 1.090 (1.017–1.188) | 1.007 | 1.089 | 1.021 |
| split | 0.991 (0.945–1.040) | 0.934 | 0.995 | 0.989 |
| ungated | 1.011 (0.972–1.057) | 0.963 | 1.011 | 0.996 |

Each ratio is the geometric mean of candidate probability divided by
reference probability for the observed maximum class (below M3, M3 to
below M4, or M4+), including quiet windows. Binary columns score each
threshold separately. The 147 original 30-day releases at ages 154–322
days span 57 mainshocks. The earliest start was May 3, 2025 and the latest
was August 28, 2026. All were indexed before the start, with a minimum
lead of 21.157 seconds. The paired bootstrap resamples 57 whole groups.
There were 21 M3+ windows, including five M4+ windows.

Against USGS the joint log gain was 11.42 nats on active and 11.33 on
quiet windows. The joint Brier score fell from 0.2640 to 0.2097.
Against V5.29 (nested) active windows gained 16.45 nats and quiet
windows lost 3.45. Weighting mainshocks equally yielded 1.137× and
1.078× respectively against USGS and V5.29. Leaving one group out at a
time gave 1.132–1.180× and 1.063–1.097× respectively.

## What to test next

Forcing the recent component on (always_local) reached 1.192× against
USGS, with a 95% interval of 1.091–1.322. This secondary comparison
motivates a new-window test. The candidate also failed to separate from
the full-history V5.38 control (persistent). Half is the V5.29/USGS
blend. Ungated, gate, slope and split are the duration-matched V5.41,
V5.43, V5.45 and V5.46 controls.

These are new target windows on familiar mainshocks. The intervals
do not account for the whole research series. The archived catalog
includes revisions. Pre-start indexing does not prove operational
processing was feasible or that internal USGS inputs were identical.
The theoretical perfect classifier scores at most 1.797× against USGS
on this panel. The continuous per-earthquake 2.37× uses a different
denominator and baseline. No external replication or promotion.

A separate implementation decoded the packed histories, integrated the
two-rate posterior by Gauss–Jacobi quadrature and used the archived
verification counts. It reproduced both point estimates to 12 decimal
places. This checks arithmetic using the same sources.

## Reproduce

Use [the pinned V5.23 archive](../v5.23/README.md#reproduce) through
setting data, Python 3.12, NumPy 2, SciPy, pandas, pytest and curl.

~~~bash
work=$(mktemp -d)
python -m forecast_v547.cohort "$data" "$work/picks47.csv"
python -m forecast_v523.fetch "$work/picks47.csv" "$work/meta" "$work/idx47.csv"
python -m forecast_v523.download "$work/picks47.csv" "$work/raw" "$work/digest47.csv"
python -m forecast_v547.replay "$data" "$work" verify
python -m forecast_v547.audit "$work/raw" "$data"
python -m pytest -q forecast_v547
~~~
