# Forecast v3: pre-registration

Status: FROZEN on 2026-12-11, before any test period was scored. Drafted after step 1 (the catalog
ceiling, which used only 2005-2019 data); development outcomes below were added before the tests.

## Question and headline bar

Can upgrades to our forecasting model beat strong ETAS by at least 5x per M6+ quake?

- **Primary metric:** gain per M6+ quake of the final v3 model over strong ETAS, both updated after every
  quake with a 1-hour reporting delay (a quake counts only one hour after it happens), in the 57 subduction
  zones. Gain per quake = exp(score / number of M6+ targets), where the score is the exact point-process
  log-likelihood difference: the sum over targets of ln(rate ratio) minus the difference in expected M6+
  counts.
- **Headline bar:** 5x. **Worth-keeping bar:** the 95% interval's lower end above 1.
- **Secondary:** the same at instant, 10-minute and 1-day delays; M7+ targets; gain over the smoothed
  map (for continuity with v1 and v2).

## Baseline

Strong ETAS as in v2: the study's per-zone fits (parameters_*_freebg_full.json, fitted on 2000-2019),
quakes of M >= the zone's completeness (M4.7 to 4.9), free Gaussian background, rates from every quake
reported before the moment forecast. For the step 3 to 5 development comparisons the baseline is refitted
the same way on 2000-2009, so that baseline and upgrade are fitted on identical data.

## Test periods

- **Deciding test: 1992-01-01 to 2000-01-01**, a hindcast nobody has scored. Models use the 2000-2019 fits;
  rates use every quake from the history catalogue (1973 on, M4.5+, ComCat) reported before the moment
  forecast. No 1992-1999 quake is used to fit, select or tune anything.
- **Secondary test: 2020-01-03 to 2026-12-04**, the v1 and v2 test period, already seen; reported for
  continuity only, never used to choose.

## Upgrades (chosen on development data only)

Each upgrade is fitted on 2000-2009 and kept only if its gain over the identically fitted baseline on
2010-2019 (M6+, 1-hour delay) has a 13-week block-bootstrap 95% interval above 1:

1. **Smaller quakes as triggers:** quakes below the zone's completeness (ComCat M4.0+ where complete by zone
   and year) trigger aftershocks but are not targets.
2. **Magnitude-dependent Omori kernel:** the Omori exponent grows linearly with the parent's magnitude.
3. **Tectonic background:** background M6+ rate from Slab2 depth and dip, distance to the trench and
   1973-onward M6+ moment release.
4. **Hour-scale learned correction:** boosted trees on catalog features at each moment and place
   (step 1's features plus the outputs of upgrades 1 to 3), with the updated model as offset only.

The kept upgrades are stacked, then blended with basic ETAS and the map (weights fitted on 2010-2016,
checked on 2017-2019, as in v2). Settings frozen in `.cache/forecast_v3/chosen_v3.json` before the test.

**Development outcomes (2010-2019, M6+, 1-hour delay, against the 2000-2009 baseline; recorded before
any test run):**

| Upgrade | Fitted on 2000-2009 | Gain per M6+ quake | 95% interval | Kept |
|---|---|---|---|---|
| 1. Smaller quakes as triggers | weight s = 0.277, triggering scale 0.834 | 1.086x | 1.037 to 1.153 | yes |
| 2. Magnitude-dependent Omori | slope 0.030 per magnitude unit, scale 1.038 | 1.003x | 0.992 to 1.015 | no |
| 3. Tectonic background | six covariates | 0.998x | 0.990 to 1.005 | no |

For the final model, the kept upgrade's two global settings (s and the triggering scale) are refitted on
2000-2019 with the study's full strong-ETAS fits, by the same instant likelihood.

| Learned correction G on S, trained 2000-2009 | G over S | S x G over B | Chosen |
|---|---|---|---|
| Tiny (100 trees, 7 leaves, at least 300 per leaf) | 1.086x (0.988 to 1.211) | 1.179x (1.072 to 1.296) | yes |
| Small (200 trees, 15 leaves) | 1.070x (0.963 to 1.209) | 1.162x (1.046 to 1.295) | no |
| Medium (400 trees, 31 leaves) | 0.978x (0.866 to 1.106) | 1.062x (0.942 to 1.190) | no |

G is kept under the approved plan's rule (gain over ETAS with its interval above 1: S x G over B is
1.179x, 1.072 to 1.296), although G's own increment over S has an interval that includes 1; the tests
report S and S x G separately so this choice can be judged.

Blend (fitted 2010-2016, checked 2017-2019): weights 0.741 (S x G), 0.209 (basic ETAS), 0.050 (map);
2010-2016 gain 1.073x; 2017-2019 check 1.039x (0.984 to 1.127). Kept (rule: check gain above 1).

## Frozen final model and test details

- **Final model:** blend of S x G (0.741), basic ETAS (0.209) and the map (0.050). S = the study's
  2000-2019 strong-ETAS fits plus quakes below completeness (ComCat M4.0+) as triggers, with (s, scale)
  refitted on 2000-2019. G = tiny boosted trees on the step 1 features plus M4.0+ recency features and S's
  own rates, trained on 2000-2019 with S as offset, one G per reporting delay (1 hour, instant, 10 minutes,
  1 day).
- **Parents:** every ComCat quake from 1973 on (depth <= 70 km, inside the zone) at or above the zone's
  completeness; M4.0 to completeness for the smaller-quake triggers. Targets come from the same catalogue.
- **Map:** 2020-2026 uses the study's map of 2000-2019 quakes; 1992-1999 uses the same 30 km smoothing of
  the zone's quakes from 1973 to 1991 (only the past). Basic ETAS uses its 2000-2019 parameters on the
  1973-onward catalogue.
- **Scores:** per 13-week block of each test period; primary M6+ at 1-hour delay against B (strong ETAS,
  same parents, same delay). Also reported: S, S x G and the final model against B at every delay; M7+;
  B against the map.

Frozen on 2026-12-11 before any 1992-1999 or 2020-2026 score of any v3 component was computed.

## Scoring and uncertainty

- ETAS-type rates and expected counts: exact, as in v2 (brute-force checks on two zones, rate error below
  1e-12 relative).
- The learned correction's expected count: Monte Carlo with control points drawn from the baseline
  intensity in the scored period, about 5 per expected quake, independent of the targets; its Monte Carlo
  standard error is reported.
- Intervals: 13-week blocks, 2,000 resamples, seed 1.
- Each test is run once. Anything changed after a test run is reported as such.
