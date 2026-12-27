# V5.64 · Later months favor the simpler declining-rate model

[Protocol and prediction lock](https://github.com/Player-i/earthquake-forecasting/commit/93d501023b2a176af862b32a2842612c2ca13757) · [Target hashes](https://github.com/Player-i/earthquake-forecasting/commit/d961f1e936db91dcb7a6585e83d750d97d8c2df8) · [Scores](summary.csv) · [Sensitivity](sensitivity.csv)

The unchanged V5.63 mixture won eight of nine comparisons with the
issued USGS forecast, but **failed the full validation gate**. One
window reached M3 and none reached M4. The five-minute public index
requirement held for every pair (minimum 390.334 s). Starts ranged
from September 25 through October 1, 2026. Original durations, circles,
depths and reporting bins applied. All nine mainshocks had been
studied earlier. These are new windows on familiar sequences.

| Joint comparison per 30-day window | Gain | Paired 95% | Adjusted lower endpoint |
|---|---:|---:|---:|
| Capped mixture / issued USGS | 1.8916 | 1.2542–3.2126 | 1.1778 |
| Capped mixture / V5.29 | 0.9810 | 0.9762–0.9883 | 0.9758 |
| V5.29 / issued USGS, secondary | 1.9283 | 1.2758–3.2810 | 1.1967 |

USGS here means the actual issued Reasenberg–Jones probabilities for
these windows. The score is the geometric probability ratio for the
observed maximum-magnitude class. Mean natural log scores were −0.1673
for the mixture and −0.8047 for USGS. Of the +5.7367 nats, +5.6104
came from quiet windows and +0.1263 from the M3-to-below-M4 class.
On the single active window the binary M3 score lost 0.1027 nats
to USGS. This distinction matters for interpreting aftershock skill.
Leave-one-group-out ratios versus USGS ranged from 1.5178 to 2.0539.
The prespecified seven-window check excluding two near prior query
buffers gave 2.0712× (1.2199–3.8732). All seven were quiet.

The forced persistent ablation lost to the mixture (mixture / forced
1.0207×). The gated variant nearly reproduced V5.29. Adding persistence
cost 0.1810 quiet nats versus V5.29 and recovered just 0.0080 active
nats. The adjusted lower bound against USGS fell below 1.30, the
candidate lost to V5.29, and no M4 hit occurred. Retain V5.29 as
a prespecified comparator on new mainshocks. No promotion, pooling
with V5.63 or claim about the continuous ETAS ensemble.

## Verification

An independent implementation decoded the 14 original issue pairs
and reproduced all probability hashes by Gauss–Laguerre integration.
It checked the first five classes against the pinned archive and
recounted the nine later decisions via chord distances using the
same hashed ComCat returns. This checks implementation agreement on
shared data. It is not external scientific replication. Enumerating
all paired bootstrap samples gives 1.2437–3.2051 for the later USGS
comparison. The table retains the preregistered 10,000-draw intervals.
Intervals with so few groups are descriptive. The 98.333% adjustment
does not account for the entire research series.

Use the [V5.63 setup](../v5.63/README.md) for `data` and `work63`.
Use a fresh external directory. A changed catalog or original release
must stop verification. Never regenerate a committed hash to pass.

~~~bash
work64=$(mktemp -d)
python -m forecast_v564.cohort "$data" "$work64/raw" "$work64/screen.csv"
cmp "$work64/screen.csv" results/v5.64/screen.csv
python -m forecast_v523.fetch "$work64/screen.csv" "$work64/meta" "$work64/idx64.csv"
python -m forecast_v523.download "$work64/screen.csv" "$work64/raw" "$work64/digest.csv"
python -m forecast_v564.study "$data" "$work64" collect
python -m forecast_v564.study "$data" "$work64" verify
python -m forecast_v564.audit "$data" "$work63" "$work64" --score
OAF_ARCHIVE="$data" OAF_AUTUMN_RAW="$work64/raw" python -m pytest -q --import-mode=importlib forecast_v564
~~~

Only the collect replay behavior changed after the score. It checks an
existing digest ledger on a fresh fetch instead of trying to recreate it.
The independent verifier and exact resampling are supplemental.
