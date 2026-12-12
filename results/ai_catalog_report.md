# Step 3 result: AI on the earthquake record beats strong ETAS by 3-6% per quake

2026-12-11. Design frozen in `ai_catalog_preregistration.md` before any model output met a 2020-2026 quake. The test ran once, as written.

## Bottom line

- **The pre-registered test passed.** On 2020-2026, a machine-learned correction to strong ETAS that sees only past quakes gained:
  - 1.057x per M6+ quake (95% interval 1.012-1.110);
  - 1.067x per M5.5+ quake;
  - 1.049x per M7+ quake.
- **It repeated on years no model had seen.** A second pre-registered test on 2005-2009, with the frozen model, gained:
  - 1.029x per M6+ quake (95% interval 1.002-1.056);
  - 1.020x per M5.5+ quake;
  - 1.014x per M7+ quake (not significant).

  So the effect is real, and about 3-6% per M6+ quake.
- **It raises the best forecast.** Against the plain map of past quakes, the best forecast goes from 2.07x to 2.19x per M6+ quake, and from 1.45x to 1.52x per M7+.
- **It holds up:**
  - leaving out any one zone keeps the gain between 1.036x and 1.065x;
  - the gain builds across 2020-2026 rather than coming from one event;
  - a constant recalibration gives nothing (1.000).
- **What it learned:**
  - Strong ETAS over-forecasts its busiest 10% of cell-weeks, where 65% of quakes happen, by about 18%, and under-forecasts the rest by about 18%. The model trims the first and lifts the second.
  - After a very busy week, it spreads the odds across the whole zone. That earned its biggest single win, in the week of the 2025 M8.8 Kamchatka quake.
- **Size of the win.** It is real but small: each M6+ quake gets 3-6% better odds.

![AI correction against strong ETAS](ai_catalog_test.png)

(a) Gain per quake over strong ETAS on the 2020-2026 test and the 2005-2009 replication, with 95% intervals from 2,000 block resamples of 13-week periods. (b) Running total of the M6+ score through the test years; the 2025 jump is the Kamchatka sequence. (c) M5.5+ quakes divided by strong ETAS's expectation, in the busiest 10% of cell-weeks by forecast rate and in the rest, with the model's average correction.

## How it works

- **Forecast.** Strong ETAS times a gain G for each 1-degree cell and week. Inside a cell the forecast keeps strong ETAS's shape, so the score change is exact.
  - The cells cover all 57 zones: 3,456 cells over 883 weeks.
  - Summed over each zone, the cell forecasts match strong ETAS's own weekly totals (zone medians 0.995-1.009; single weeks 0.90-1.10).
- **Model.** G comes from gradient-boosted trees (scikit-learn, Poisson loss) on 24 features. Each is computed from quakes before the week began, or from strong ETAS's own earlier forecasts:
  - recent and long-term quake counts in the cell and around it;
  - where ETAS has been running hot or cold;
  - largest recent quake, and time since the last M6+ nearby;
  - depth, and a b-value proxy.

  No coordinates, dates or zone names are features.
- **Training and selection.**
  - Trained on 2010-2019 M5.0+ quakes (10,788).
  - Settings chosen by fitting 2010-2016 and scoring 2017-2019. The pick was small trees with light shrinkage: 25 trees of 31 leaves, the forecast change scaled by 0.75. On 2017-2019 it gained 1.034x per M5.5+ quake and 1.028x per M6+.
  - Then refit on all of 2010-2019 and frozen.

## Results on 2020-2026

| Quakes | Count | Strong ETAS expected | Model expected | Score (nats) | Gain per quake (95%) | Zones where the model wins | Gain over the map |
|---|---|---|---|---|---|---|---|
| M6+ (primary) | 511 | 524.8 | 532.6 | +28.3 | 1.057 (1.012-1.110) | 27 of 51 | 2.19x (strong alone 2.07x) |
| M5.5+ | 1,752 | 1,911.2 | 1,937.9 | +113.3 | 1.067 (1.016-1.136) | 31 of 57 | |
| M7+ | 57 | 42.5 | 43.2 | +2.7 | 1.049 (1.003-1.100) | 14 of 21 | 1.52x (strong alone 1.45x) |

**Replication on 2005-2009** (frozen in `ai_catalog_backtest_preregistration.md` before any 2005-2009 output was computed; same model, nothing refitted)

| Quakes | Count | Strong ETAS expected | Model expected | Score (nats) | Gain per quake (95%) | Zones where the model wins | Leaving out one zone |
|---|---|---|---|---|---|---|---|
| M6+ (primary) | 508 | 403.2 | 414.4 | +14.4 | 1.029 (1.002-1.056) | 30 of 50 | 1.020-1.033 |
| M5.5+ | 1,554 | 1,455.0 | 1,494.6 | +30.7 | 1.020 (1.001-1.039) | 37 of 54 | 1.016-1.024 |
| M7+ | 43 | 33.0 | 33.9 | +0.6 | 1.014 (0.960-1.061) | 13 of 21 | 1.00-1.03 |

The only code change, a start-week parameter, left the 2020-2026 features identical (checked: zero difference). These years sit inside strong ETAS's 2000-2019 fitting window, as the training years did, so they test the AI part only.

**What drives it**

How much of the M5.5+ score is lost when one feature is scrambled:
- strong ETAS's own rate for the cell-week: 294 nats;
- quakes in the whole zone last week: 63;
- days since the last M6+ nearby: 21;
- largest quake nearby in the past year: 20;
- quakes in the cell over the past 10 years: 12.

**Checks**

- **Score by year.** Running M6+ score at each year end:

  | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
  |---|---|---|---|---|---|---|
  | 1.6 | 11.7 | 12.6 | 17.1 | 17.3 | 27.8 | 28.3 |

- **One zone at a time.** The largest single-zone share is the Okhotsk-Pacific zone (Kamchatka 2025): +12.1 of the 28.3. Without it the gain is still 1.036x.
- **The biggest single week.** The week of 25 July 2025 scored +12.8.
  - It holds the M8.8 Kamchatka quake of 29 July. An M7.4 nine days earlier had made the zone's previous week very busy.
  - The model raised the zone's expected M6+ count for that week from strong ETAS's 0.31 to 0.78.
  - It gave 1.7 to 10.5 times strong ETAS's odds in the 7 cells where the week's 10 M6+ quakes struck, most of them far from the foreshock, along the M8.8's rupture.
  - The lesson it learned from 2010-2019: after a very busy week, the next big quakes can come from anywhere in the zone, not only near the activity.
- **Is it just flattening? (after the fact).** Raising strong ETAS's rate to a single power fitted on 2010-2019 (0.93) gives 1.017x per M6+ quake. That is a third of the model's gain, so the trees add more than a recalibration. At M7+ the flattening alone matches the model (1.050x).

**Limits**

- **Gridded score.** The gain is measured on 1-degree cells. The official exact-location score of strong ETAS plus this correction is strong's score plus this gain, because the correction is constant within a cell.
- **The validation peak sat at the smallest tree count checked (25).** A smaller model might do as well; I did not look further, to keep the test clean.
- **The test years are now spent.** 2020-2026 has been used once for this model, so any new model tested there is a second look. Truly new data start now.

## What this means for the goal

- **Where the best forecast stands.** It is now 2.19x better than a plain map per M6+ quake, and 1.52x per M7+.
- **Tonight's two new ideas:**
  - GPS slow slip added nothing worldwide;
  - catalog AI added 3-6%, in two separate periods.
- **What 50x would take.** A signal that shows up before most big quakes. Neither test found one.

Most promising next steps:
1. **Bank prospective results.** Run the frozen model each week from now. Every week is then a fresh test that nobody has looked at.
2. **Settle the Sumatra lead.** Ask the Earth Observatory of Singapore, which runs the 49-station SuGAr network, for data after March 2023, and score them with the frozen detector.
3. **Go deep where the data are densest.** Combine everything in one model for Japan, scored against strong ETAS plus this correction:
   - about 1,450 GPS stations in the Nevada archive, several times more than the Chile, New Zealand or Cascadia areas (172-254 each);
   - tremor, low-frequency quake and slow-slip catalogs in the University of Tokyo's Slow Earthquake Database.

## Files

- `ai_catalog_test.png`: the figure.
- `ai_catalog_preregistration.md` and `ai_catalog_backtest_preregistration.md`: the frozen designs.
- Code: `aicat/grid.py`.
- In the work cache, `.cache/aicat/`:
  - model: `final_model.pkl` (sha256 abcff12d...), `chosen.json`, `selection_grid.csv`;
  - test: `test_results.json`, `test_diag.npz`, `test_feature_importance.csv`, `test_score_by_zone_M6.csv`;
  - flattening check: `posthoc_flatten.json`;
  - replication: `backtest_2005_2009.json`, `backtest_cum6.npy`.
