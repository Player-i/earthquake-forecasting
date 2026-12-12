# Forecast v2: updated after every quake, plus ideas from other fields

2026-12-11. Every choice was made on 2010-2019 and frozen in `forecast_v2_preregistration.md` before the test years were touched; the test ran once.

## Bottom line

- **Past 10x, if the forecast updates fast.** On 2020-2026 (511 M6+ quakes), the final forecast gains **11.8x per M6+ quake over the plain map** (95% interval 6.6-20.8) when it updates the moment each quake is catalogued. With a reporting delay it drops:
  - 10 minutes: 8.4x;
  - 1 hour: 6.0x;
  - 1 day: 2.5x;
  - forecast once a week, as in the study: 2.07x.
- **Almost all of that comes from updating after every quake, not from the new ideas.** Strong ETAS updated the same way already reaches 11.4x. The gain sits in the first hours of aftershock sequences: in 2010-2019, 15% of M6+ quakes struck within an hour of their main trigger and carried 47% of the summed log gain.
- **The ideas from other fields add 2-4%.**
  - The pre-registered primary test passed: 1.039x per M6+ quake over strong ETAS updated the same way (1.003-1.074).
  - On the 2005-2009 replication: 1.019x (0.991-1.048), same direction, not significant.
  - Only the weather-style blend is clearly real: +2.0% on 2020-2026 and +1.6% on 2005-2009, significant in both.
- **M7+ (57 quakes):** the final forecast reaches 3.3x over the map with instant updates (1.45x weekly) and 2.1x with a one-hour delay. The new ideas aren't significant at M7+.
- **What it means.** The 10x is real for a forecast that updates within minutes. It comes from aftershocks being predictable right after a big quake; it does not see mainshocks coming any better.

![Gains by update speed](forecast_v2_test.png)

(a) Gain per M6+ quake over the map on 2020-2026, by how soon each quake starts to count, for strong ETAS and the final forecast; weekly is the study's forecast issued once a week. (b) The final forecast against strong ETAS updated with the same delay, on 2020-2026 and on the 2005-2009 replication. Intervals: 95%, from 2,000 resamples of 13-week blocks.

## The ladder on 2020-2026

Gain per quake over the map:

| M6+ (511 quakes) | instant | 10 min | 1 hour | 1 day |
|---|---|---|---|---|
| Strong ETAS, updated after every quake | 11.4 | 8.1 | 5.8 | 2.4 |
| + rupture shapes | 11.4 | 8.1 | 5.8 | 2.4 |
| + blend with basic ETAS and the map | 11.7 | 8.3 | 6.0 | 2.5 |
| + AI correction (final) | **11.8** (6.6-20.8) | **8.4** (4.7-14.9) | **6.0** (3.7-9.9) | **2.5** (2.0-3.2) |
| Final vs strong ETAS at the same delay | 1.039 (1.003-1.074) | 1.038 (1.003-1.072) | 1.036 (1.001-1.068) | 1.039 (1.000-1.076) |
| Final vs the weekly study forecast | 5.7 (3.6-8.8) | 4.0 | 2.9 (2.0-4.3) | 1.22 (1.07-1.40) |

The weekly study forecast scores 2.07x (1.69-2.56).

| M7+ (57 quakes) | instant | 10 min | 1 hour | 1 day |
|---|---|---|---|---|
| Strong ETAS, updated after every quake | 3.1 | 2.6 | 2.1 | 1.3 |
| Final forecast | **3.3** (1.7-6.5) | **2.7** | **2.1** | **1.4** |
| Final vs strong ETAS at the same delay | 1.045 (0.93-1.18) | 1.04 | 1.04 | 1.03 |

The weekly study forecast scores 1.45x (1.04-2.07).

## Replication on 2005-2009

The 2000-2004 map gives a few quakes exactly zero chance, so gains over it are unbounded there; the models are compared directly.

| M6+ (508 quakes) | instant | 1 hour | 1 day |
|---|---|---|---|
| Strong ETAS updated vs the weekly study forecast | 5.2x (3.6-7.8) | 2.8x (2.2-3.6) | 1.02x (0.84-1.23) |
| Final vs strong ETAS at the same delay | 1.019 (0.991-1.048) | 1.020 (0.993-1.050) | 1.033 (1.004-1.063) |
| Blend step alone | 1.016 (1.005-1.029) | 1.016 (1.006-1.028) | 1.026 (1.016-1.038) |
| AI step alone | 0.999 (0.98-1.02) | 1.000 | 1.002 |

At M7+ (43 quakes) the final forecast equals strong ETAS (1.000). The blend helps (1.034, 1.002-1.071), but the AI step hurts (0.933, 0.886-0.991).

## The ideas, one by one

- **Weather nowcasting (update after every quake).** The big lever: 2.07x to 11.4x on 2020-2026 for strong ETAS itself.
- **Weather ensembles (blend).** Weights from 2010-2016: 93.3% strong ETAS, 5.3% map, 1.4% basic ETAS. It works by giving quakes in quiet places a non-zero chance. +2.0% on 2020-2026, +1.6% on 2005-2009, both significant.
- **Physics (rupture shapes).** M6.5+ quakes spread their aftershock zone along a line on the local Slab2 strike, at half the Wells and Coppersmith (1994) rupture length. +0.5% at M6+ (not significant). +3-4% at M7+, borderline. Strong ETAS already widens big quakes' zones by magnitude.
- **Epidemics (each sequence's own spread rate, like R_t).** Each quake's productivity was updated from its own aftershocks so far. It helped on 2010-2016 at every prior strength tried and hurt on 2017-2019 at every one, so it was dropped before the test.
- **AI correction (boosted trees, refreshed weekly).**
  - Results: +1.4% on 2020-2026 (not significant), nothing on 2005-2009, and harmful at M7+ there.
  - Why it fades: last night's 3-6% gain came mostly from what a weekly forecast cannot see. Once the forecast updates after every quake, there is little left for it.

## Checks

- **The weekly re-run reproduces the study:** 2.069x at M6+ and 1.451x at M7+ on 2020-2026 (study: 2.07x and 1.45x).
- **The engine:**
  - its rates equal st_lib's C rate to 2e-15;
  - its weekly expected counts equal the weekly engine exactly;
  - its cell-week totals equal its window totals (1.000000);
  - brute force on two zones (scalar loops and adaptive quadrature, stretched kernels, no delay and one hour) agrees within 4e-15.
- **Quake counts:** all three scorers count the same quakes (511 M6+, 57 M7+, 1,752 M5.5+).
- **Calibration on 2010-2019:** strong ETAS updated after every quake expects 637 M6+ quakes against 680 observed in 2010-2016, and 218 against 208 in 2017-2019.
- **No duplicate entries.** 12 M6+ quakes had a trigger within 2 minutes and 20 km. All are separate catalog events with their own IDs and magnitudes, and any delay of 10 minutes or more drops them.

## Limits

- **Real-time data are rougher.** The test uses ComCat's final catalog. A real-time forecaster sees first estimates, whose locations and magnitudes for big quakes get revised in the first minutes to hours. So the instant and 10-minute numbers are upper limits; the 1-hour number (6.0x) is the more realistic headline.
- **A second look at the test years.** 2020-2026 was used once before, for last night's model. Everything here was frozen on 2010-2019 first, and 2005-2009 serves as the replication.
- **The map's empty spots.** The map is exactly zero far from past quakes. That inflates every model's gain over it equally, so comparisons between models are unaffected.
- **Rupture direction.** Rupture shapes use the Slab2 strike for every M6.5+ quake, including those off the plate interface.

## Next steps

1. **Measure the real-time version.** Log the updated forecast live from the USGS real-time feed. Each week then gives an honest score that includes first-estimate errors, which is the number that matters for an operational 10x.
2. **Keep the blend, drop the AI step.** Add more blend members, such as smoothed maps at several widths. Confirm on new data before relying on it.
3. **Better mainshock forecasts need new data.** Seeing mainshocks coming, the real prediction problem, still needs a new signal. The Japan deep dive (GPS, small quakes, slow-earthquake catalogs) remains the best candidate.

## Files

- `forecast_v2_test.png`: the figure.
- `forecast_v2_preregistration.md`: the frozen design.
- Code in `forecast_v2/`:
  - `engine.py`: forecasts updated after every quake;
  - `score.py`, `cells.py` and `evaluate.py`: scoring;
  - `bruteforce.py`: the independent check.
- In the work cache, `.cache/forecast_v2/`:
  - results tables: `final_test_results_2020_2026.csv`, `final_rep_results_2005_2009.csv`;
  - AI model: `ai/final_model_v2.pkl`;
  - check outputs: `bruteforce_check.csv`, `ai/cell_total_check.csv`.

References: Wells, D. L., and Coppersmith, K. J. (1994), New empirical relationships among magnitude, rupture length, rupture width, rupture area, and surface displacement, Bulletin of the Seismological Society of America 84, 974-1002.
