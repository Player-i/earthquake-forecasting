# Steps 1 and 2: target earthquakes, data, and the ETAS baseline

**Result.** The standard short-term model (ETAS) barely raises the odds before big subduction earthquakes. Its probability gain per earthquake, compared with a model that treats every day as average, is 1.23 in the years it was fitted on (2010-2019) and 1.44 in years it never saw (2020-2026). On the region-days with GPS coverage it is 1.22 and 1.11. This is the number a slow-slip model has to beat.

![ETAS odds before each M7+ subduction earthquake](etas_baseline_gains.png)

Each point is one M7+ subduction earthquake: the ETAS forecast for the day it struck, divided by the region's average day. Filled points had at least 5 GPS stations within 200 km in the year before. Dotted line: start of the unseen years.

## Data
- Targets: 94 of the 258 M7+ earthquakes in USGS ComCat from 2010-01-01 to 2026-12-10, kept if no deeper than 70 km, reverse faulting (T axis plunge of at least 45 degrees) and within 300 km of a subduction boundary (Bird 2003). Targets within 150 km of a larger one share its region: 56 regions.
- GPS: 35 targets had at least 5 NGL stations within 200 km with data in the prior year; 1,688 daily station records (NGL IGS20, 2.2 GB) are downloaded for step 3.
- Catalogue: ComCat M4.5+, 1990 to 2026, 232,177 events. ETAS uses M5+ within 300 km of each region centre, no deeper than 100 km. Completeness (maximum curvature + 0.2) is 5.0 or better in 55 of 56 regions.

## Model
Temporal ETAS (Ogata 1988): background rate per region plus triggering K exp(alpha (M - 5)) (t - t_i + c)^-p from each earlier M5+ event. Fitted by maximum likelihood on 2000-2019, with events from 1990 as history; K, alpha, c and p shared by all regions. Fitted values: K 0.0214, alpha 1.585 (0.688 per magnitude unit in base 10), c 18 minutes, p 1.076; b-value 1.078 (Nandan et al. give 1.05 for the global M5+ catalogue).

Scoring: a forecast for each day at 00:00 UTC from all earlier events. The gain per earthquake is the exponential of the mean log-likelihood difference per target against the constant-rate model, counting every region-day of the period, so days with raised odds and no earthquake count against the model.

## Checks
- Analytic gradient matches finite differences (largest relative error 3e-9).
- 30 simulated catalogues with known parameters: median fitted K 0.0126 (true 0.0135), alpha 1.63 (1.60), c 0.011 (0.010), p 1.127 (1.12), background 0.031 (0.030).
- A fit from a different starting point lands on the same parameters and likelihood.
- Daily forecasts equal a brute-force integration of the rate to 6 decimals.

## Results
| Scored on | Targets | Gain per earthquake |
|---|---|---|
| all regions, 2010-2019 (fit years) | 54 | 1.23 |
| all regions, 2020-2026 (unseen) | 40 | 1.44 |
| GPS-covered region-days, 2010-2019 | 23 | 1.22 |
| GPS-covered region-days, 2020-2026 | 14 | 1.11 |

68 of 94 targets struck on a day when ETAS rated the odds below average. 6 had odds above 10 times average, all inside an active sequence (largest: the 2014 Iquique M7.7 aftershock, 97 times; the 2025 Kamchatka sequence, 16 to 29 times).

## Limits
- This is basic temporal ETAS in 300 km circles. Published refinements (space-time kernels, magnitude-dependent Omori decay, spatially varying parameters) forecast better, and the final test should beat the strongest of them.
- Regions are centred where target earthquakes happened. That is fair for comparing two models on the same regions, but a prospective test needs a fixed grid.
- A few targets are reverse events inside the subducting plate shallower than 70 km (for example Fukushima 2021 and 2022); an interface-only list needs the Slab2 plate model.
- The fitted p is close to 1, so the branching ratio over infinite time is 1.08; daily forecasts are not sensitive to that tail.

## Files
- targets_m7_subduction.csv: the 94 targets with region, GPS station count and period.
- etas_baseline_targets.csv: ETAS daily and instantaneous odds before each target.
