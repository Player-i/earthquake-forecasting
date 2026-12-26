# V5.31 · Transfer to previously unscored longer-lag issues

[Protocol](https://github.com/Player-i/earthquake-forecasting/commit/c3e62b32f404958557ae54a147cf41fe6f8a14fa) · [Release lock and scorer](https://github.com/Player-i/earthquake-forecasting/commit/f69122f7600b5abfc92e9253811ae4874451ca8c) · [Scores](summary.csv)

**The fixed half blend passed this transfer criterion.** It gained
1.073× per weekly decision on the maximum-magnitude class with both
marginal point gains above one. Joint Brier fell from 0.1434 to 0.0945.
The blend uses USGS probabilities. V5.29 uses published inputs and
scored higher in a secondary comparison.

| Probability score | Blend / USGS (95%) | V5.29 / USGS (95%) | Perfect / USGS |
|---|---:|---:|---:|
| Joint | 1.073 (1.031–1.118) | 1.137 (1.056–1.225) | 1.314 |
| M3+ | 1.045 (0.995–1.094) | 1.076 (0.970–1.178) | 1.227 |
| M4+ | 1.018 (1.003–1.044) | 1.034 (1.006–1.082) | 1.102 |

The 26 sequences had nominal issue ages of 9–140 days. Starts ran
from December 11, 2024 to September 19, 2026 with the embargo intact.
All 52 product hashes matched. Indexing preceded each start by at least
156 seconds. All 26 had complete label pairs. Separate scalar arithmetic
verified the estimate. Intervals use 10,000 paired draws of 25 groups
formed by overlapping circles and weeks.

**Only two weeks had M3+ activity**, one reaching M4+. Five distinct
M3+ events contributed to those outcomes. Quiet weeks supplied 85.8%
of the log gain. The 14 decisions through day 28 gained 1.074× jointly.
All 12 later weeks were quiet and gained 1.071×. The sample depends on
historical product availability. This cannot establish real-time skill
on active sequences or independent external replication. V5.30 failed
its earlier 67-case test. Even perfect forecasts fall short of 50× here.
V5.25 remains unchanged.

## Reproduce

Set data from the [V5.23 archive instructions](../v5.23/README.md#reproduce).
Use an empty external cache. Credit to USGS ComCat and the
[issued forecasts](https://earthquake.usgs.gov/data/oaf/).

~~~bash
work=$(mktemp -d)
python -m forecast_v531.cohort "$data" "$work/cohort.csv"
python -m forecast_v523.fetch "$work/cohort.csv" "$work/meta" "$work/index.csv"
python -m forecast_v523.download "$work/cohort.csv" "$work/products" "$work/digest.csv"
python -m forecast_v531.replay "$data" "$work" verify
python -m pytest -q forecast_v531
~~~
