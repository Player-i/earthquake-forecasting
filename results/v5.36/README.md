# V5.36 · Aftershock timing adds little to the weekly count model

[Registration](https://github.com/Player-i/earthquake-forecasting/commit/3dac1101f919e8349c29f2d1459377cf7039aa12)
· [Release lock](https://github.com/Player-i/earthquake-forecasting/commit/4a7c5f0adb1b676befcdeabe86963bff6dd4f3d4)
· [All paired results](summary.csv)

**Do not advance V5.36.** At ten days after each mainshock, the new
model assigned 1.181× the geometric probability USGS gave the observed
maximum magnitude category in the next week. V5.29 already achieved
1.179×. The direct ratio between them was 1.0015 (0.967–1.039).
The 2.37× target exceeds this sample's mathematical ceiling of 1.544×,
even for an oracle assigning probability one to every observed category.
The earlier continuous space-time gain per earthquake has different units.

| Comparison on 138 new weeks | Joint ratio (95%) | M3+ | M4+ |
|---|---:|---:|---:|
| Adaptive / issued USGS | 1.181 (1.090–1.284) | 1.160 | 1.020 |
| Adaptive / V5.29 fixed decay | 1.002 (0.967–1.039) | 0.990 | 1.005 |
| Adaptive / half-USGS blend | 1.057 (1.007–1.106) | 1.040 | 1.011 |
| Adaptive / without small events | 1.001 (0.999–1.004) | 1.001 | 1.000 |
| Adaptive / static mixture | 1.002 (0.970–1.032) | 0.993 | 1.001 |

Joint Brier fell from 0.224 for USGS to 0.131. The 125 quiet weeks
contributed +27.62 nats against USGS. The 13 with M3+ lost 4.66 nats.
Just two weeks reached M4+. Removing any one group gave 1.157–1.203×.
Only 22 histories supplied smaller events. The earlier 78 weeks scored
1.215× against USGS and 1.019× against V5.29. The 60 in 2026 scored
1.139× and 0.979× respectively. Intervals are paired and pointwise.

The original 2026 V5.35 California diagnostic moved from 1.056× to
1.209× versus USGS on 12 decisions with no M4+ hit. Across the 67
original V5.23 decisions in 2026 the ratio was 0.9995× against USGS.
These examined subgroups are unsuitable for model selection.

## Design and limitations

The [model](../../forecast_v536/model.py) averages three decay rates
using the exact pre-cutoff times in the USGS product. It analytically
integrates the uncertain rate and future week. No new observations enter
after cutoff. Fixed p=1 reproduced V5.29 to 1e-12. Every release passed
both file checks and every reported outcome agreed with an independent
recount of the archived extract. The shortest public index lead was
16.437 seconds. Historical availability does not prove timely delivery.

The 138 weeks were disjoint in space-time from V5.23 and V5.31 target
windows. The sequences were familiar, and eligibility depended on their
earlier releases. Nearby seismicity, selective reporting and the revised
November verification catalog limit generalization. This tests a standalone
weekly model. The original continuous ensemble is a separate experiment.

## Reproduce

Use the [V5.23 download](../v5.23/README.md#reproduce) through setting
data, plus Python 3.12, NumPy 2, pandas, curl and pytest. From the
repository root run the following. Keep raw downloads outside the checkout.

~~~bash
work=$(mktemp -d)
python -m forecast_v536.cohort "$data" "$work/picks.csv"
python -m forecast_v523.fetch "$work/picks.csv" "$work/meta" "$work/index.csv"
python -m forecast_v523.download "$work/picks.csv" "$work/raw" "$work/digest.csv"
python -c 'import sys
from forecast_v536.cohort import prior
prior().to_csv(sys.argv[1], index=False)' "$work/old.csv"
python -m forecast_v523.download "$work/old.csv" "$work/raw" "$work/old_digest.csv"
python -m forecast_v536.replay "$data" "$work" verify
python -m pytest -q forecast_v536
~~~
