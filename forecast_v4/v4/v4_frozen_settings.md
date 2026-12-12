# v4 frozen settings (forecast_v4, tag v4)

Frozen 2026-12-11 from development data only: fits on 2000-01-01 to 2010-01-01, scores on 2010-01-01 to 2020-01-03 (888 M6+ quakes, 95 M7+, 54 zones with targets), 1-hour reporting delay. No forecast was scored on 1983-1991, 1992-1999 or 2020-2026. Code: forecast_v4/v4/ (v4lib.py, dev_*.py, v4_final.py, check_final_object.py). Machine-readable settings: final/v4_frozen.json. Every number below is read from the files named next to it in .cache/forecast_v4/v4/.

## The frozen model

v4 = 0.7631 x (BE x G_delay) + 0.1673 x basic ETAS + 0.0696 x map (linear pool of rate densities of quakes at or above each zone's completeness). BE x G_delay = BE(t, x) exp(f_delay(t, x) + alpha_delay).

Harness object: `v4_final.build(delay)` (delay 1/24, 0, 10/1440 or 1 day) returns an h2h model named "v4" (prepare, log_rate, expected); `v4_final.save_period_inputs(period, delay, path, allow_test=...)` saves its inputs for h2h.merge_inputs. Expected counts: BE's exact count plus a control-variate Monte Carlo term over controls drawn from BE's own intensity (9.6 per expected quake, seed 31000 + zone index), with its variance.

## Frozen choices and their development evidence

| # | Choice | Frozen value | Development evidence |
|---|---|---|---|
| 1 | Base | BE (forecast_v4/be: Nandan-style global ETAS with per-delay scale factors on background, quakes above completeness and M4 auxiliary quakes) | base x G over B, 2010-2019: BE 1.244 (1.094 to 1.441), Nandan-style 1.231 (1.082 to 1.429), S 1.193 (1.083 to 1.318) (dev_base_results.csv). Second control-seed set: BE 1.2451, Nandan-style 1.2338 (dev_variants.csv). Paired: BE x G over Nandan x G 1.010 (0.996 to 1.026), over S x G 1.043 (0.983 to 1.108) (dev_base_pairs.csv). BE's 1% lead over Nandan-style held on both control-seed sets (seed-to-seed change 0.2% or less), so it is above control-seed noise, though inside sampling noise; BE kept. |
| 2 | Base fit for the final | BE refitted on 2000-2019 by forecast_v4/be (fit_be_2000_2019.pkl); parents: every zone_m40 ComCat quake from 1973 | development used the same family fitted on 2000-2009 (fit_be_2000_2009.pkl); BE over B reproduced here as 1.195 (1.077 to 1.348) (forecast_v4/be reported 1.194) |
| 3 | Learned correction G | forecast_v4/corr's tiny boosted trees ({'learning_rate': 0.05, 'max_iter': 100, 'max_leaf_nodes': 7, 'min_samples_leaf': 300, 'l2_regularization': 1.0}), baseline feature set (66 features), M5+ training targets, BE as offset, controls drawn from BE's own intensity (4.8 per expected quake) | G over BE, 2010-2019: 1.040 (0.998 to 1.082), Monte Carlo SE 0.0020 nats per quake, largest single control 1.6% of its block's expected count; size and feature set from corr's development on S (tiny and the full baseline set best) |
| 4 | Blend | weights (BE x G, basic ETAS, map) = (0.7631, 0.1673, 0.0696); kept | fitted on 2010-01-01 to 2017-01-06 (680 M6+): blend over BE x G 1.0494; checked on 2017-01-06 to 2020-01-03 (208 M6+): 1.050 (0.990 to 1.135), above 1, so kept (dev_blend.json). Development parts: basic ETAS refitted on 2000-2009 (K 0.0283, alpha 1.347, c 0.0118, p 1.055; dev_basic_2000_2009.json; forecast_v3 used the study's 2000-2019 fit here) on the study catalogue, spread by forecast_v2's 2000-2009 map; map = that 30 km map with its 2000-2009 rate |
| 5 | Blend parts for the final | h2h.BasicETAS (the study's 2000-2019 basic ETAS, parents from 1973) spread by h2h.PastMap (30 km smoothing of M >= mc quakes from 1973 to the period start), as forecast_v3's final | weights from development (row 4) |
| 6 | Final G | retrained per delay on 2000-01-01 to 2020-01-01 rows (BE 2000-2019 at that delay, controls 4.8 per expected quake, seed 7000 + zone index): 1h: 230215 rows, 20645 M5+ targets, alpha 0.1415, 66 features; instant: 242650 rows, 20645 M5+ targets, alpha 0.1395, 66 features; 10min: 236087 rows, 20645 M5+ targets, alpha 0.1405, 66 features; 1d: 227359 rows, 20645 M5+ targets, alpha 0.1521, 56 features (10 constant 1-day-window features dropped) | final/G_<delay>.pkl, G_<delay>_info.json |
| 7 | Scoring object | expected counts from 9.6 controls per expected quake, seed 31000 | the object's code path reproduces development BE x G exactly (ln rates at the 888 targets within 4e-15, block expected counts identical; check_final_object_part1.json); frozen objects for all four delays build finite inputs on 2019 Q4 (no scoring; check_final_object_part2.json) |

## Development head-to-head (harness, 2010-2019, 1 hour; v4 over each model)

| Challenger | M6+ raw gain (95% CI) | zones won | M6+ level-matched | M7+ raw | M7+ level-matched |
|---|---|---|---|---|---|
| B | 1.305 (1.143 to 1.539) | 33/54 | 1.300 (1.154 to 1.497) | 1.329 (1.102 to 1.634) | 1.254 (1.051 to 1.552) |
| S | 1.202 (1.057 to 1.443) | 28/54 | 1.203 (1.072 to 1.413) | 1.151 (0.984 to 1.294) | 1.096 (0.959 to 1.222) |
| ETAS-STAI | 1.274 (1.132 to 1.465) | 34/54 | 1.273 (1.141 to 1.436) | 1.306 (1.082 to 1.605) | 1.242 (1.037 to 1.539) |
| Nandan | 1.114 (1.052 to 1.192) | 32/54 | 1.114 (1.064 to 1.167) | 1.135 (1.006 to 1.255) | 1.081 (0.972 to 1.191) |
| BE | 1.092 (1.045 to 1.146) | 34/54 | 1.101 (1.058 to 1.146) | 1.078 (0.965 to 1.190) | 1.060 (0.954 to 1.167) |
| ETAS-ensemble | 1.089 (1.011 to 1.196) | 29/54 | 1.092 (1.025 to 1.176) | 1.091 (0.965 to 1.215) | 1.047 (0.936 to 1.161) |
| RECAST | 1.203 (1.094 to 1.328) | 34/54 | 1.208 (1.109 to 1.319) | 1.130 (0.939 to 1.393) | 1.085 (0.906 to 1.343) |
| SxG | 1.094 (1.020 to 1.187) | 33/54 | 1.087 (1.009 to 1.185) | 1.129 (0.996 to 1.286) | 1.134 (0.998 to 1.287) |
| FERN | 1.861 (1.598 to 2.199) | 41/54 | 1.664 (1.482 to 1.869) | 2.163 (1.565 to 2.969) | 1.726 (1.252 to 2.425) |
| FERN+ | 1.613 (1.392 to 1.897) | 38/54 | 1.599 (1.373 to 1.885) | 1.870 (1.345 to 2.643) | 1.879 (1.356 to 2.654) |
| BExG | 1.050 (1.018 to 1.083) | 29/54 | 1.035 (1.002 to 1.070) | 1.037 (0.969 to 1.122) | 1.043 (0.974 to 1.129) |

Source: dev_h2h_v4_2010_2019.csv (dev_v4_summary.csv). Nandan = Nandan-style global ETAS; SxG = corr's S x G; BExG = v4 without the blend; RECAST and FERN/FERN+ from their agents' saved development inputs. The blend weights were fitted on 2010-2016, so 680 of the 888 M6+ targets are in-sample for the three blend weights.

Without the Tohoku zone (PA\OK#0; 779 M6+), dev_h2h_v4_no_tohoku.csv: v4 over BE 1.057 (1.024 to 1.089); v4 over ETAS-ensemble 1.032 (0.989 to 1.072); v4 over SxG 1.058 (1.011 to 1.106); v4 over Nandan 1.066 (1.025 to 1.105); v4 over B 1.206 (1.119 to 1.299); BE x G over BE 1.020 (0.977 to 1.062).

## Every try (step 4 was not triggered: v4 beat every challenger with the interval above 1)

- be_base: G over its base 1.040 (0.998 to 1.082), base x G over B 1.2435, over BE 1.040 (0.998 to 1.082), over S x G 1.043 (0.983 to 1.108)
- be_base_s2: G over its base 1.042 (0.999 to 1.082), base x G over B 1.2451, over BE 1.042 (0.999 to 1.082), over S x G 1.044 (0.987 to 1.106)
- nandan_base: G over its base 1.051 (0.993 to 1.112), base x G over B 1.2312, over BE 1.030 (0.985 to 1.075), over S x G 1.032 (0.973 to 1.095)
- nandan_base_s2: G over its base 1.053 (0.994 to 1.114), base x G over B 1.2338, over BE 1.032 (0.988 to 1.077), over S x G 1.035 (0.976 to 1.100)
- be_mt55: G over its base 1.071 (1.028 to 1.112), base x G over B 1.2798, over BE 1.071 (1.028 to 1.112), over S x G 1.073 (1.009 to 1.143)
- be_mt55_s2: G over its base 1.074 (1.030 to 1.118), base x G over B 1.2835, over BE 1.074 (1.030 to 1.118), over S x G 1.076 (1.011 to 1.150)
- nandan_mt55: G over its base 1.084 (1.021 to 1.149), base x G over B 1.2698, over BE 1.062 (1.013 to 1.111), over S x G 1.065 (0.997 to 1.137)
- nandan_mt55_s2: G over its base 1.084 (1.024 to 1.147), base x G over B 1.2701, over BE 1.063 (1.017 to 1.108), over S x G 1.065 (0.999 to 1.136)
- Report-only alternative (not adopted): the same pipeline with G trained on M5.5+ targets: blend weights (0.8311, 0.1642, 0.0048), check 2017-2019 1.030 (0.987 to 1.094); v4-alt over BE 1.105 (1.054 to 1.164), over the ETAS ensemble 1.102 (1.021 to 1.216), over S x G 1.107 (1.030 to 1.206); without Tohoku over BE 1.069 (1.034 to 1.104), over the ensemble 1.044 (1.000 to 1.085) (dev_h2h_v4_alt_mt55_*.csv). Chosen after looking at 2010-2019, so its development numbers carry selection bias.
- Stacking (challengers' ln rate ratios to B as G features): challenger rates computed at the BE rows (dev_be_train_lr.pkl, dev_be_eval_lr.pkl); stopped before any fit once step 4 turned out not to be needed.

## Caveats

- The margin over the equal-weight ETAS ensemble is the thinnest (lower bound 1.011); without the Tohoku zone it is 1.032 (0.989 to 1.072). M7+ intervals against BE, the ensemble, S, RECAST and S x G include 1.
- G's own gain over BE is concentrated in the Tohoku zone (without it BE x G over BE 1.020 (0.977 to 1.062)); the blend supplies the rest.
- Development BE and Nandan-style over B differ from forecast_v4/be's reported 1.194 and 1.170 by under 0.002 (same fits, harness targets from zone_m40).
