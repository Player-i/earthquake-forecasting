# Seven matched EarthquakeNPP configurations

## Question and estimands

Test whether the previously specified starting V3 correction improves joint point-process log likelihood for the same M3+ targets as ETAS when given the same history in each of the seven official EarthquakeNPP configurations. Use each configuration's own lower history threshold, with an additional M3-only history comparison in the same region, same catalog and same dates. Retain the SCEDC M3-only arm once and link to it from both other SCEDC arms. Report M4+ as a secondary extension even for sparse catalogs. Use the original California data only. Do not pool or rank arms as independent replications.

Primary comparator is target-recalibrated ETAS. Also report standard ETAS multiplied by the empirically fitted target fraction. Report all outcomes, including ties and reversals. This is an extension of the Stockman fixed-target approach to joint regional time and reporting-cell scores. The original EarthquakeNPP scores cover the full magnitude range and use different spatial conventions.

## Calendars, data, and separation

Use release 26d18048e1ca8ff2b02c7016b993de48ed0760f5. Use its polygons, official magnitudes and ETAS config clocks, plus validation starts from the published split table. All UTC windows include the left boundary and exclude the right. Auxiliary history, fit start, validation start, test start and end follow.

| Input | History | Auxiliary | Train | Validation | Test | End |
|---|---:|---|---|---|---|---|
| ComCat | 2.5 | 1971 | 1981 | 1998 | 2007 | 2020-01-17 |
| SCEDC | 2.0, 2.5, 3.0 | 1981 | 1985 | 2005 | 2014 | 2020 |
| WHITE | 0.6 | 2008 | 2009 | 2014 | 2017 | 2021 |
| San Jacinto QTM, Salton Sea QTM | 1.0 | 2008 | 2009 | 2014 | 2016 | 2018 |

Years indicate January 1. Start with the published truncated CSV. Undo location jitter by deterministic prefix RNG inversion, restore common millisecond times, then filter using the official polygon. Magnitudes use floor(m/0.1 + 0.5) × 0.1. Include threshold equality. No jitter flags, IDs, projections based on full data, future observations, or marks at query times enter the correction. Both arms use the same reported locations, times and magnitudes in the entire causal history. Events earlier in the evaluation window update history after origin. Use strictly earlier times for every event and integration query. This retrospective replay assumes immediate reporting. Do not train or select across regions, since California events and test windows overlap.

Generate development prefixes separately. Use training only to predict validation. Use training plus validation for the final independent refit, with unchanged specification. No search, exclusions, architecture selection, threshold tuning or adjustments after seeing any test scores. Save fitted models, dev hashes, score code and protocol before materializing the new test tables. Check the split and forecast identities before scoring. Test windows were analyzed previously in this project, so these results are historical replication, not prospective evidence.

## Fixed forecast and scoring

Refit the ETH ETAS model at each cutoff using the official starting values and geometry. Apply the in-sample fraction at or above the target to standard intensity and exposure. The calibrated comparison estimates nonnegative amplitudes for a uniform background, a 5th-nearest-neighbor auxiliary Gaussian map (minimum 0.5 km), and triggers from parents above and, where applicable, below target. Fit only to development targets and full development exposure. Match V3 from the original SCEDC experiment, including 400 boosting iterations, 15 leaves, minimum leaf 200, learning rate .05, L2 of 1, catalog, ETAS and coordinate features and a .90 corrected plus .10 standard intensity mixture. Keep this unchanged on small samples. Fit one correction per target with four draws per expected M3 event and the appropriate target mass. Use the same ETAS integration measure on both arms. The standard and recalibrated controls use analytic time integrals. Use identical 0.001 degree reporting cells clipped to each polygon. Retain the region integration convention, including the local planar trigger approximation.

Charge expected target counts throughout the entire interval including quiet time. Evaluate corrected mass with two independent stratified streams per assessment interval, 16 draws per expected M3 event in each stream with a floor of 12 per 30-day block. Use all events and a final partial block. Compute exp[(LL_A − LL_B)/N], N the number of common targets. Also report nats, expected counts, and the sensitivity to each stream. Primary intervals use 10,000 paired circular draws of contiguous two-block runs. Report six-block runs and removal of any adjacent six-block span as sensitivity. Suppress unreliable intervals for short, unsupported or degenerate resamples, retaining absolute scores when there are no targets. Intervals are descriptive and pointwise. They omit refitting, multiple testing, past model selection, numerical and catalog uncertainty.
