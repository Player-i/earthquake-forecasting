# Forecast v4: head-to-head pre-registration

Status: FROZEN on 2026-12-11, before any forecast of any model was computed or scored on 1983-1991, 1992-1999
or 2020-2026 for this round. (1992-1999 and 2020-2026 were scored once before, for v3 only.)

## Question

Does v4 beat every strong challenger, head to head on the same catalog with the same information, at
forecasting M6+ quakes in the 57 subduction zones?

## Models (all fitted or trained on 2000-2019 only; ComCat M4.0+ parents from 1973; same zones and delays)

| Name in results | What it is | Development gain over B (2010-2019, 1 h) |
|---|---|---|
| B | Strong ETAS, the study's per-zone fits | 1 |
| S | B plus M4.0 to completeness quakes as triggers | 1.086 (1.037 to 1.153) |
| ETAS-STAI | Strong ETAS with time-varying completeness (mirrors ETH etas 4.1 mc="var"; USGS WORLD Mc(t), Page et al. 2016) | 1.023 (0.998 to 1.056) |
| Nandan | Nandan et al. 2021 style global ETAS: one magnitude-dependent kernel, M4.0+ sources, zone backgrounds, time-varying completeness | 1.170 (1.060 to 1.304) |
| BE | Nandan plus per-delay scale factors (background, main and M4 triggering), the best ETAS found | 1.194 (1.076 to 1.347) |
| ETAS-ensemble | Equal-weight mixture of B, ETAS-STAI, Nandan and BE | v4 over it 1.089 |
| RECAST | Official RECAST code (temporal neural point process, Dascher-Cousineau et al. 2023) times B's spatial density; scored at the 1-hour delay only | 1.085 (1.02 to 1.17) |
| FERN+ | Official FERN notebook code (Zlydenko et al. 2023) with M4.0+ input features, adapted to the zones; scored at the 1-hour delay only | 0.81 (0.73 to 0.89) |
| final (v3) | Frozen v3 (2000-2019 fits, as tested in forecast_v3) | 1.179 (its S x G part, step 6) |
| v4 | See below | 1.31 (development, blend in-sample on 2010-2016) |

## v4 (settings in .cache/forecast_v4/v4/final/v4_frozen.json)

- v4 = 0.8311 x (BE x G) + 0.1642 x basic ETAS + 0.0048 x the 30 km map (rates of quakes at or above completeness).
- G: boosted trees (learning rate 0.05, 100 trees, 7 leaves, at least 300 per leaf, l2 1.0) on the catalog
  feature set of forecast_v3 plus BE's rate, background share and background density; trained on M5.5+ targets
  against controls drawn from BE's own intensity (4.8 per expected quake); BE as offset; one G per delay, trained
  on 2000-2019; constant features dropped.
- Development evidence (fit 2000-2009, score 2010-2019, 888 M6+): BE x G(M5.5+) over BE 1.071 (1.028 to
  1.112); with the blend, v4 over BE 1.105 (1.054 to 1.164), over the ETAS ensemble 1.102 (1.021 to 1.216).
  The blend weights were fitted on 2010-2016 and checked on 2017-2019 (1.030, 0.987 to 1.094).
- Disclosure: v4 was first frozen with G trained on M5+ targets. Before any test-period forecast, it was switched
  to M5.5+ targets because that version scored higher on development against every challenger (paired gain over
  the M5+ version 1.029, 1.014 to 1.044, and 1.032, 1.016 to 1.046 on a second set of control seeds). Its
  development numbers therefore carry a small selection bias; the test numbers do not.

## Tests

- **Primary: 1983-01-01 to 1992-01-01.** Never scored for any model. 669 M6+ quakes in 51 zones, 68 M7+. Its
  catalog is poorer than 2000-2019's (quakes above completeness at 0.68x the rate, M4.0 to completeness at
  0.24x, small magnitudes mostly mb), which every model faces alike.
- **Secondary: 1992-01-01 to 2000-01-01** (703 M6+) and **2020-01-03 to 2026-12-04** (511 M6+; already seen).
- Delays: 1 hour primary; instant, 10 minutes and 1 day secondary (RECAST and FERN+ at 1 hour only, for CPU
  cost). M7+ secondary.

## Scores

- Gain per M6+ quake of each model over each other: exp of the mean exact point-process score (log rate ratios
  at the targets minus the difference in expected M6+ counts). 95% intervals from 2,000 bootstrap resamples of
  13-week blocks, seed 1, with Monte Carlo variance of expected counts included.
- Also: zones won with a sign test; a level-matched score (one constant per model and period so its expected
  M6+ total equals the observed total); results without the Tohoku zone.

## Decision rule

- v4 surpasses a challenger if, on 1983-1991 at the 1-hour delay, the 95% interval of v4's gain over it lies
  above 1.
- **v4 surpasses the best** if that holds for every challenger above.
- Each test runs once with frozen models. If v4 fails against any challenger, that is the result; v4 is not
  changed and re-run on these periods. The next step would be a prospective test.
