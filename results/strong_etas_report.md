# Strong ETAS: the bar for the slow-slip step

57 subduction zones worldwide, ComCat M4.5+ quakes 1990-2026, weekly forecasts 2010-2026. Built 11 December 2026.

## Result

On 2020-2026, years that no model was fitted on, the strongest ETAS version built here beats basic ETAS by **1.44x per M7+ quake** (95% interval 1.03-2.16) and **1.64x per M6+ quake** (1.38-1.91). Against a plain map of where quakes have struck before, it gains 1.45x per M7+ quake and 2.07x per M6+ quake. These are the bars for the slow-slip step: a model with slow slip has to beat this one, not basic ETAS.

![Strong against basic ETAS](strong_etas_gains.png)

**a**, Gain of strong over basic ETAS per quake, with 95% intervals from 2,000 resamplings of the zones. The fit years (888 M6+ and 95 M7+ quakes) are scored with every map rebuilt from 2000-2009 quakes (see below); the unseen years have 511 M6+ and 57 M7+ quakes. **b**, Odds of each 2020-2026 M7+ quake relative to the map, from the forecast made at the start of its week; points above the dashed line got higher odds from the strong model.

## How it was built

- **Data.** ComCat M4.5+ quakes 1990-2026, depth 70 km or less, inside 57 zones drawn within 300 km of the subduction boundaries of Bird's PB2002 plate model. Completeness is M4.7-4.9 per zone.
- **Strong ETAS.** The ETH Zurich `etas` package 4.1.0: aftershocks spread in space by a distance kernel that widens with magnitude, Omori decay with a long-term taper, and a place-dependent background.
- **Basic ETAS.** Aftershock rate in time only, fitted jointly across zones with one background rate per zone, spread over each zone by the map.
- **Map (the reference).** Quakes of 2000-2019 smoothed with a 30 km Gaussian, at each zone's constant rate.
- **Forecasts.** One per 7-day week from 1 January 2010 (883 weeks), each using only quakes from before the week began, with every aftershock generation: direct aftershocks exactly, later generations through a renewal equation, computed by my C code from the package's fitted values.
- **Score.** Probability gain per quake: the full Poisson log-likelihood ratio (log rate at each target minus the expected count) divided by the number of targets, then exponentiated. The targets are all 1,399 M6+ quakes in the zones, 152 of them M7+, including all 94 M7+ thrust quakes of step 1. Each zone's b-value sets the M6+ and M7+ share of the rate, the same for every model.

## Choosing the variant

Four variants were fitted per zone on 2000-2014 and scored on 2015-2019:

| Variant | Log-likelihood vs standard, per held-out quake | Zones where best |
|---|---|---|
| Standard | 0 | 3 |
| b-positive | -0.055 | 0 |
| Place-dependent background | +0.025 | 12 |
| Both | -0.029 | 0 |

The comparison stopped after 15 zones, which hold 6,632 of the 10,130 held-out quakes (65%): the verdict was clear, and the largest zones took up to 11 minutes per fit. The place-dependent background won. It was refitted on 2000-2019 for all 57 zones and frozen before any 2020-2026 scoring.

**Fitted values** (median over the 41 zones with at least 200 fitted quakes): b-value 1.08; productivity exponent 1.12; Omori c 4 minutes and decay exponent 0.89, with a 16-year taper; aftershocks spread over a scale of 13 km around an M4.7, wider for larger quakes (gamma 0.64, rho 1.23); branching ratio 0.93 (interquartile range over all zones 0.74-0.99); 6% of fitted quakes counted as background.

## Scores

| | M6+, 2010-2019 | M6+, 2020-2026 | M7+, 2010-2019 | M7+, 2020-2026 |
|---|---|---|---|---|
| Quakes | 888 | 511 | 95 | 57 |
| Basic ETAS vs map | 1.20 (1.01-1.44) | 1.27 (1.04-1.54) | 1.09 (0.86-1.31) | 1.00 (0.79-1.30) |
| Strong ETAS vs map | 1.66 (1.40-1.97) | 2.07 (1.65-2.53) | 1.78 (1.21-2.64) | 1.45 (1.00-2.31) |
| Strong vs basic | 1.39 (1.14-1.68) | 1.64 (1.38-1.91) | 1.63 (1.09-2.66) | 1.44 (1.03-2.16) |
| Expected quakes: strong / basic / map | 841 / 902 / 814 | 524 / 581 / 563 | 70 / 81 / 68 | 42 / 51 / 47 |

Gains per quake, with 95% intervals from resampling zones. The 2010-2019 columns use maps rebuilt from 2000-2009 quakes; their rates were fitted on 2000-2019, so those years are in-sample for every model.

## Why the fit years needed new maps

As first scored, the strong model lost to basic ETAS in 2010-2019: 0.86x per M6+ quake and 0.63x per M7+ quake. The cause is hindsight. The map that both the reference and basic ETAS use was built from 2000-2019 quakes, so it already held the 2010-2019 targets and their aftershocks, and it put high rates exactly where they struck. Rebuilding every map from 2000-2009 quakes only (the reference, the basic model's map and the strong model's background), with all rates left as fitted, turns this into 1.39x and 1.63x in favour of the strong model. The 2020-2026 scores need no change, since their maps end in 2019.

## Where the gain comes from

The strong model's highest odds in 2020-2026 all came from quakes that had just struck at the same spot:

- South Sandwich M7.1, 22 Aug 2021: 110x (basic 21x), 84% of it from an M5.5 six days earlier, 5 km away.
- Peru M7.2, 28 Jun 2024: 60x (basic 0.87x), from an M6.0 twelve days earlier and an M5.2 six days earlier, both within 5 km.
- Vanuatu M7.0, 8 Jan 2023: 47x (basic 0.83x), 89% of it from an M5.3 three days earlier, 5 km away.
- Loyalty Islands M7.7, 10 Feb 2021: 46x (basic 1.6x), from an M5.2 and an M5.0 a week earlier, 15-18 km away.
- Kamchatka M8.8, 29 Jul 2025: 26x (basic 6.5x), from aftershocks of the 20 July M7.4 within 10 km.

Basic ETAS sees the same quakes but spreads their effect over the whole zone. Of the 57 M7+ quakes in 2020-2026, the strong model gave 29 odds above 1x and 28 below; where nothing has struck nearby, its odds fall below the map's. That is where slow slip has to add information.

## Checks

- The package's own fast tests: 222 passed, 7 skipped, 0 failed.
- My forecast code against the package's functions: the triggering kernel agrees to 1.6e-15 (relative), the time integral to 5.6e-14.
- Against the package's own simulations: weekly zone counts for 2 zones over 11 weeks, 200 runs each (standard variant), agree to a ratio of 1.001 (pooled z -0.18). For the final fits, the triggered counts in the weeks of 5 M7+ quakes from 2020-2026 (300 runs each, 5,000 for Peru) agree within 4% inside 100 km of the three epicentres that carry most of the gain, and all 10 disk and zone counts agree within noise.
- Parameter recovery from simulated catalogues (standard variant, 2 zones, 2 seeds each): background rate, c, omega and d come back; the effective productivity exponent within 0.1; the taper and the branching ratio come back low (branching ratio 3-13% low).
- Forecasts use only quakes from before each week (checked in the code); within-week cascades multiply the direct rate by 1.09-2.26 (median 1.55), in line with the simulations.
- The fit-year odds, rebuilt quake by quake, reproduce the zone totals.

## Limits

- The variant was chosen on 15 of 57 zones, and the simulation checks are smaller than planned (11 weeks of 200 runs instead of 20 weeks of 1,000).
- Every model under-forecasts M7+ quakes (57 observed against 42-51 expected in 2020-2026; 95 against 68-81 in 2010-2019): extrapolating each zone's b-value from M4.7 to M7 makes large quakes too rare. All models share this, so the comparisons hold, but absolute M7+ odds run low.
- The 7-day window misses foreshocks inside the same week: the Kermadec M8.1 of 4 March 2021 came less than 2 hours after an M7.4 and got 0.27x.
- The background smoothing is fixed at 30 km, and the published variant whose aftershock decay depends on magnitude is left out.
- Poisson scoring; real weekly counts vary more than Poisson counts.
- One zone (BH/CL#0) had a polygon corner moved 0.01 degrees to get past a projection error in the package.

## Next step

Step 3: add the slow-slip signal to this model (the package's `bg_term` input can carry it as an extra rate term) and score it on 2020-2026 against strong ETAS. 1.45x per M7+ quake and 2.07x per M6+ quake over the map are the numbers to beat.

Files: `strong_etas_targets.csv` (one row per M6+ quake: odds under basic and strong ETAS, the years each map was built from, ComCat id) and `strong_etas_gains.png`.
