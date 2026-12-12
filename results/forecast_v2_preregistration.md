# Forecast v2: pre-registration of the final test

Written 2026-12-11, after every choice was made on 2010-2019 and before any forecast-v2 output for 2020-2026 or 2005-2009 was computed or looked at. Approved plan: "Forecasts updated after every quake, plus epidemic, rupture and ensemble ideas".

## Frozen forecast

1. **Strong ETAS updated after every quake.**
   - The study's fits (2000-2019) and kernel.
   - The rate at any moment is computed from all earlier quakes; expected counts are the exact time integrals.
   - Code: `forecast_v2/engine.py`.
2. **Sequence spread rates (epidemic R_t): rejected.**
   - Productivity updated from each quake's own aftershocks gained on 2010-2016 at every prior strength tried (0.5 to 30; best 1.009x per M5+ quake).
   - It lost on 2017-2019 at every one (0.94-0.998x per M6+ quake), so it is not used.
3. **Rupture shapes.**
   - Quakes of M6.5+ spread their distance kernel over 11 points on a line through the epicentre.
   - The line runs along the strike of the nearest Slab2 point within 150 km.
   - Its length is 0.5 x 10^(-2.44 + 0.59 M) km: half the Wells and Coppersmith (1994) subsurface rupture length, all slip types.
   - Stretch 0.5 was chosen on 2010-2016 from 0.5, 1, 1.5, 2 and 3.
4. **Blend** (weights fitted on 2010-2016 by likelihood):
   - 0.93277 x the above;
   - 0.01427 x basic ETAS updated after every quake, spread by the map;
   - 0.05296 x the map.
5. **AI correction**, refreshed weekly: G per 1-degree cell and week multiplies the blend.
   - `.cache/forecast_v2/ai/final_model_v2.pkl` (sha256 5ac98d48539eb81d...): 100 trees of 31 leaves, minimum leaf 1,000, L2 1, alpha 1.
   - 26 features known at the week's start: last night's 24, plus log10 hours since the last M4.95+ quake in the 3 x 3 block, plus the block's spread rate (prior 1).
   - Trained on 2010-2019 M5.0+, chosen on 2017-2019 M5.5+.

The map of each period is the study's, built from quakes 2000-01-01 to the period's start.

## Checks already passed (2010-2019 and engine)

- Rates equal st_lib's C rate to 2e-15.
- Weekly expected counts equal the weekly engine exactly.
- Cell-week totals equal the engine's window totals (1.000000).
- Brute force on two zones (scalar loops, adaptive quadrature), at no delay and a one-hour delay: within 4e-15.

## Test (run once)

- **Periods:**
  - test: the study's test weeks, 2020-01-03 to 2026-12-04;
  - replication: 2004-12-31 to 2010-01-01.
- **Reporting delays:**
  - none: primary, as in the approved plan;
  - 10 minutes, 1 hour and 1 day: secondary. A quake counts for forecasts only that long after it happened; the weekly AI correction is unchanged.
- **Primary.** The final forecast (blend plus AI) against strong ETAS updated the same way, per M6+ quake on 2020-2026, no delay.
  - Success: gain above 1 with the 95% interval above 1.
  - Interval: 2,000 resamples of 13-week blocks, seed 1.
- **Secondary:**
  - the same at each delay, at M7+, and on 2005-2009;
  - every rung against the map;
  - the final forecast against the study's weekly strong ETAS, re-run per period. The re-run must reproduce the study's 2.07x (M6+) and 1.45x (M7+) on 2020-2026.
