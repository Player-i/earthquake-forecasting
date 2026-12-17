# V5.32 · Fresh catalog check of the longer-lag transfer

[Protocol](https://github.com/Player-i/earthquake-forecasting/commit/0c0c1439764a5d3fa35b690f8259ece5515a6f71) · [Response lock](https://github.com/Player-i/earthquake-forecasting/commit/d7ad71b9fa2d38b1996846609f40cc0bf466188a) · [Sensitivity](summary.csv)

All 52 threshold counts from 26 direct [USGS ComCat](https://earthquake.usgs.gov/fdsnws/event/1/)
queries matched the archived counts. Recomputing every comparison and
interval reproduced [V5.31](../v5.31/summary.csv). The primary weekly
maximum-magnitude gain for the half blend against issued USGS was
**1.073× (paired 95% interval 1.031–1.118)**. Leaving out each of
25 groups in turn gave 1.061–1.080×. No week and circle intersected
a scored V5.23 week and circle. Removing overlapping cases therefore
left the estimate unchanged.

Of +1.831 total nats, +1.572 came from 24 quiet weeks and +0.260
from the two weeks containing all five distinct M3+ earthquakes.
Only one earthquake reached M4+. This is the same small transfer
sample. A second extraction helps check label handling but adds no
statistical evidence from new sequences. No outside team has verified
the result here. Keep the existing [V5.25 test](../../forecast_v525/PROTOCOL.md)
sealed. Longer issue ages and the rarity of active weeks limit transfer.

## Reproduce

After [V5.31](../v5.31/README.md#reproduce), use the same external data
and work directories. Fresh queries contain generated timestamps.
Refresh mode permits changed response hashes while checking the same
release IDs, counts, scores and sensitivity results. With the original
local responses, verify mode also requires all 26 exact byte hashes.

~~~bash
python -m forecast_v532.verify "$data" "$work" refresh
python -m pytest -q forecast_v532
~~~
