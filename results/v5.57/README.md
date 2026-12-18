# V5.57 — unchanged V5.47 does not replicate on remaining historical months

[Protocol](https://github.com/Player-i/earthquake-forecasting/commit/407adb614bc871c1e86a0bfa7288f518b0848b7a) · [Source lock](https://github.com/Player-i/earthquake-forecasting/commit/59250a46cf4886fb3d4f126e2eb042ceb890f8ad) · [Full scores](summary.csv)

The unchanged V5.47 predictor lost to issued USGS and V5.29 on these
12 residual historic windows. The V5.56 secondary diagnostic gained
relative to V5.47 but not demonstrably against USGS (0.9852, paired
95% 0.9633–1.0069). Neither should be promoted based on these results.

| Reference | Joint ratio (paired 95%) | Adjusted 98.333% lower endpoint |
| --- | ---: | ---: |
| usgs | 0.9701 (0.9409–0.9989) | 0.9340 |
| half | 0.9641 (0.9347–0.9910) | 0.9279 |
| always_local | 1.0234 (1.0133–1.0350) | 1.0120 |
| fixed_regime | 0.9700 (0.9366–1.0016) | 0.9289 |
| gate | 0.9804 (0.9417–1.0313) | 0.9338 |
| nested | 0.9583 (0.9268–0.9871) | 0.9194 |
| persistent | 1.0031 (0.9685–1.0527) | 0.9631 |
| regime | 0.9702 (0.9462–0.9908) | 0.9402 |
| regime_down | 1.0192 (0.9191–1.2064) | 0.9094 |
| regime_up | 0.9712 (0.9243–1.0085) | 0.9126 |
| slope | 0.9633 (0.9294–0.9935) | 0.9214 |
| split | 1.0031 (0.9685–1.0527) | 0.9631 |
| ungated | 0.9913 (0.9550–1.0409) | 0.9483 |
| v556 | 0.9847 (0.9720–0.9953) | 0.9688 |

All 12 original issues passed the five-minute indexing requirement.
There was one M3+ window which also reached M4. V5.47's log differences
versus USGS were -0.0222 active and -0.3418 quiet nats. The attainable
perfect-classifier ceiling was 1.0485× versus original USGS on these
specific months, so even perfect class forecasts would not reach 1.3×
on this panel. No adjustment of target or interval was made.
The panel comprises older target windows on familiar mainshocks and
is too small to establish independent generalization. This result
does not invalidate the separate V5.47 finding on 147 decisions;
it limits the evidence for its transfer. Do not pool overlapping
mainshock groups across versions.

## Reproduction

Use the pinned V5.23 archive and external raw cache, after fetching the
verified source pairs using the screen file.
```bash
python -m forecast_v557.cohort "$data" "$work/picks57.csv"
python -m forecast_v523.fetch "$work/picks57.csv" "$work/meta" "$work/idx57.csv"
python -m forecast_v523.download "$work/picks57.csv" "$work/raw" "$work/digest57.csv"
python -m forecast_v557.study "$data" "$work" verify
python -m pytest -q forecast_v557
```
No raw catalogs, weights or caches are in Git.
