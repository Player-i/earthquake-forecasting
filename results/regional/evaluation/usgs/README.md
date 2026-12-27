# Can the public archive measure first crossings?

**There was no active forecast below M4 in the archive.** Of 14,435 USGS versions on 252 event IDs, only one seed was reported below 3.95. None of its 72 updates reported even one M3+ aftershock. The 6,877 updates with M3+ activity on 163 event IDs all had seeds that already reached M4+. A larger file of later updates to these sequences cannot make them eligible for the first M4+ task.

The matched panels previously scored by this project contained no observed first M5+ or M6+ event. This audit uses only forecast data to check whether that was surprising.

| Earlier matched panel | M5+ eligible weeks | Sum of M5+ probabilities | M6+ eligible weeks | Sum of M6+ probabilities |
|---|---:|---:|---:|---:|
| 47 early releases | 12 | 0.062 | 36 | 0.069 |
| 386 follow-up weeks | 133 | 0.109 | 343 | 0.089 |
| Total | 145 | 0.171 | 379 | 0.158 |

Summing published probabilities estimates the number of positive forecast weeks if USGS risks are well calibrated. There are repeated mainshocks. Do not multiply probabilities as if the observations were independent. Forecast thresholds overlap. Never add across thresholds. Reported zeros can also reflect rounding.

For a broader feasibility check, allow one earliest forecast per event identifier and threshold, without claiming a valid evaluation. Require an archived technical metadata record, an observation floor at or below 2.95, at least one M3+ aftershock, a below-threshold seed, a reported count of zero at the threshold, and an issued fixed-bin seven-day probability. Across issue ages from one through three days, only 24 identifiers were eligible at M5+ and 54 at M6+. Their probabilities summed to 0.211 and 0.159. Even allowing all reported ages gave just 48 and 138 identifiers, with sums of 0.330 and 0.349. This screen omits full publication, alias, maturity, embargo, geometry and prior-use checks. The groups overlap one another and the matched panels. They provide no new validation results. Exposures are descriptive and are neither hard bounds on realized positives nor estimates of statistical power.

To test the original claim, collect issue-time snapshots before thresholds are reached. Request products for smaller seeds as well as larger ones, with the exact technical histories, observation cutoff, public release time, region, completeness, forecast bins and verification windows. Keep every eligible quiet case. Fix the evaluation cohort and forecast rules in advance. Do not keep sampling until a favorable result appears. The archive does not establish that official products exist for the smaller seeds. A same-input offline replay of an agency method on those seeds would answer a separate research question.

## Reproduction

Run python capacity.py from this folder to rebuild [capacity.csv](capacity.csv) and [inventory.json](inventory.json) using the forecast-only [projection](exposure.csv). The script requires only standard Python in this mode. Original forecast probabilities were checked against both project panels. Seed uses the technical mainshock magnitude when available and the published mainshock magnitude as fallback for the inventory. Negative observation counts indicate a missing bin and never qualify.

Rebuild the projection with pandas and the data folder from the [pinned V5.23 source archive](https://github.com/azaho/sci-archive1/releases/download/sci-06/06f1084f1a744733582e3a63a15947e064177f533a4b86e4f26b2d410d2df3b2.zip). Supply the local project results folder containing escalation/evaluation/issued.csv and renewal/evaluation/late.csv, or their equivalents from the previous evaluation downloads. Run python capacity.py --extract PATH_TO_DATA PATH_TO_RESULTS. File digests are checked before parsing, only named forecast columns are selected from the upstream scored file and there is no verification data input to this audit. Credit USGS ANSS ComCat and the historical archive maintainers.
