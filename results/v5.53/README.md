# V5.53: prior chronological calibration did not transfer

[Protocol](../../forecast_v553/PROTOCOL.md) · [Frozen release lock](https://github.com/Player-i/earthquake-forecasting/commit/61d09675c34bb3153e2d90cfe1c1340e2543de0c) · [Full score ledger](summary.csv)

The two regularized log-odds offsets learned on pre-2026 weekly
decisions did not improve on V5.47 on the 2026 day-63 weeks.
Keep V5.47 and the earlier V5.29 anchor. The calibration sample
contains 122 decisions from 63 groups, with only five M3+ and two M4+
hits, after two post-deadline revisions exclusions. Parameters are
recomputed in memory and are not stored. See calibration.json for counts.

| Reference | Joint ratio (paired 95%) | 98.333% lower endpoint |
|---|---:|---:|
| usgs | 1.0522 (0.9739–1.1299) | 0.9554 |
| half | 1.0201 (0.9818–1.0546) | 0.9715 |
| active_only | 1.0009 (0.9954–1.0072) | 0.9948 |
| always_local | 0.9959 (0.9607–1.0174) | 0.9492 |
| cal_usgs | 1.0192 (0.9905–1.0520) | 0.9852 |
| gate | 0.9877 (0.9569–1.0085) | 0.9472 |
| mark_only | 0.9970 (0.9778–1.0090) | 0.9717 |
| mixture | 0.9978 (0.9827–1.0088) | 0.9783 |
| nested | 1.0027 (0.9897–1.0205) | 0.9874 |
| persistent | 0.9778 (0.9038–1.0234) | 0.8754 |
| slope | 1.0028 (0.9902–1.0199) | 0.9879 |
| split | 0.9684 (0.8779–1.0234) | 0.8422 |
| ungated | 0.9808 (0.9247–1.0158) | 0.9038 |

30 of 35 new 2026 releases had at least 300 seconds of public index lead.
Five shorter leads are retained only in sensitivity. All 30 primary
weeks came from distinct mainshocks, with two M3+ and one M4+ hits.
The 1.052× joint ratio versus USGS is inconclusive. The 95% interval
against V5.47 includes parity; active windows lost 0.842 nats compared
with USGS. Joint Brier was 0.07571 versus 0.09835 for USGS, and M4
binary likelihood ratio was 0.9817. The theoretical perfect-category
ratio was 1.271× versus this particular USGS panel. No live performance
claim. The 66 older reserved day-63 weeks remain unscored.

## Reproduce

Use the V5.23 pinned archive and the original V5.44 and V5.49
forecast pairs for the selected training releases in an external work
directory. See their respective README.md reproduction commands.
Use Python 3.12, NumPy, SciPy, pandas, pytest and curl.

~~~bash
python -m forecast_v553.cohort "$data" day63 "$work/day63.csv"
cmp "$work/day63.csv" results/v5.53/screen.csv
python -c 'import pandas as p,sys; d=p.read_csv(sys.argv[1]); d[d.t0>=p.Timestamp("2026-01-01").value//10**6].to_csv(sys.argv[2],index=False)' "$work/day63.csv" "$work/picks53.csv"
python -m forecast_v523.fetch "$work/picks53.csv" "$work/meta" "$work/idx53.csv"
python -m forecast_v523.download "$work/picks53.csv" "$work/raw" "$work/digest53.csv"
python -m forecast_v553.study "$data" "$work" verify
python -m pytest -q forecast_v553
~~~
