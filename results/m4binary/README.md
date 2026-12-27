# M4+ aftershocks | The 30% gain did not survive the historical checks

**Keep the original round-29 model as the research baseline and USGS as the operational reference.** The new search crossed 30% on the same 47 active weeks used to choose its changes. Repeating selection without access to the week being scored reversed that gain. Zero additional eligible active sequences could be independently verified.

![Full historical search compared with separate selection for each omitted week](stability.png)

## What the scores mean

A sequence qualifies as active if the USGS release already reported at least one M3+ aftershock. The forecast asks whether at least one recorded M4+ earthquake occurs in the next seven days, in the issued circle and depth range. We score both the eight weeks with an M4+ and the 39 weeks without one. A gain of 30% means 1.30 times the geometric mean probability assigned by USGS to what happened. It does not measure a percentage increase in earthquakes detected.

| Historical comparison with issued USGS | Active weeks | M4+ gain | Expected M4+ weeks | Brier score |
|---|---:|---:|---:|---:|
| USGS reference | 47 | — | 11.39 | 0.0842 |
| Previously frozen round 29 | 47 | +10.1% | 8.88 | 0.0547 |
| New round 25, same data used to choose weights | 47 | +30.9% | 8.42 | 0.0015 |
| Choose weights on the other 46 weeks each time | 47 | −12.7% | 6.84 | 0.0859 |
| Also exclude that outcome from later calibration fits | 47 | −11.4% | 6.94 | 0.0862 |
| Choose weights only from earlier mature weeks | 47 | −13.0% | 6.61 | 0.0888 |

Lower Brier scores are better. The last three rows test the selection process. Each uses different weights for different weeks. **None is an independent test of a single frozen model.** The original recipe, the proposals and their order reflect prior research and development results. Even the chronological replay benefits from that knowledge. In that replay an outcome could influence weight selection only once the target week had ended at least 28 days before the next issue cutoff.

The early period spans December 2024 through November 2025 and contains 25 active sequences. The later period spans January through September 2026 and contains 22. Both were previously inspected. The December 2025 embargo remained intact. Selecting the new weights on the early period alone and holding them constant through the later period gave **−31.0%** on the 22 later weeks. The estimate uses the original dated M4+ calibration, which still updates from eligible earlier outcomes.

## Why the result is fragile

The full search raised confidence sharply. The final candidate assigned under 1% M4+ probability to 34 weeks and over 99% to six. The previous model did that on 13 and zero weeks respectively. The full development gain increased from +26.0% to +29.7% in round 24 when the model pushed probabilities farther from 50%. In the leave-one-week-out diagnostic the gain fell from +2.3% to −11.5% in that step.

For example, sequence `nn00914068` had 21 earlier M3+ aftershocks, none reaching M4. An M4+ did occur in the target week. USGS assigned 13.57% and the original model 25.80%. The new model assigned 98.23% after selection on the full sample. When weights were chosen using only earlier mature weeks, that probability fell to **0.09%**. Across the eight M4+ weeks the chronological replay lost 11.54 natural log units to USGS. It recovered only 5.00 units on weeks without M4+.

* The maximum possible binary gain with perfect knowledge was +32.47% in this sample. The new recipe gave the observed binary outcome 98.8% geometric mean probability.
* Keeping the full selected recipe fixed and removing one case from scoring at a time gives +26.1% to +31.6%. In a separate hypothetical check, changing just one of the 39 negative outcomes to positive drops the gain below 30% in every case. The resulting range is +5.4% to +29.6%. No actual outcome was changed for the reported benchmark.
* A paired 95% bootstrap interval for the full development gain is +16.4% to +51.1%. For the chronological diagnostic it is −37.8% to +12.8%. The 20,000 resamples use connected groups of overlapping forecast circles and weeks. The 47 groups here are singletons. These descriptive intervals hold predictions fixed and omit model-selection uncertainty.
* Replacing the numerical integration inputs with finer independent draws gave +31.2% in development. That check reuses all 47 outcomes.

## Independent data audit

We checked 14,435 US forecast versions across 252 mainshock IDs in the pinned archive. We excluded 162 earlier IDs including the embargo, 26 previously studied late-issue IDs and 11 separate autumn IDs. The following counts describe the 53 remaining IDs.

| Reason unavailable | Mainshocks |
|---|---:|
| Mature but updates occurred after forecast start | 31 |
| Only immature matching forecasts | 4 |
| Missing issue age | 9 |
| No version at 1–7 days | 8 |
| No paired weekly M3 and M4 bins at that age | 1 |

There were 84 mature active releases on 13 of those mainshocks. All 84 were late, the closest by 37.01 seconds. A release updated after its forecast week began cannot qualify. Repeated updates cannot serve as independent sequences.

Two previously frozen active autumn forecasts still need verification. The available catalog extract began November 10, 2026, before the required dates of November 21 and December 10. The original V5.24 raw responses were unavailable. Direct public USGS requests returned HTTP 403 and the cloud configuration denied the requested network grant. The published aggregate for another forecast cannot supply the missing case labels.

We also recorded nine V5.43 and three V5.66 releases in the [reservation inventory](reserved.csv). Those belong to separate studies. We did not establish their active status, query their targets, or score them. The newer V5.25 window remains protected.

## What was frozen

A fresh agent proposed each of 25 changes. Some drafted proposals in parallel. The search applied each in order to the current probabilities, accepted 17 and stopped at the first 1.30 crossing. We used the binary M4+ log score alone for selection, kept the smaller-event probability conditional on no M4+ fixed and left all 105 inactive forecasts unchanged. Proposals received issue-time variables and incumbent risk. We used historical development errors to guide which hypotheses to try. None of the additional panels supplied labels or USGS probabilities for tuning.

The challenger uses counts and plausible histories derived from them. The issued window, volume and target were matched with USGS. Access to identical raw event-level inputs was unverified. The two local model locks preserve reproducibility without providing an external timestamp.

**Next decision.** Keep both recipes unchanged until a disjoint panel can be verified. Save both forecasts before outcomes, include every eligible active week, wait for the entire panel to mature, and compare each model with USGS once. Keep the two autumn cases separate. Stop tuning on the 47 historical cases.

* [Code and reproduction](../../m4binary/README.md) · [Protocol](../../m4binary/PROTOCOL.md) · [Frozen recipe](lock.json) · [Round log](rounds.csv)
* [All historical scores](scores.csv) · [Per-week results](active_cases.csv) · [Chronological scores](forward.csv) · [Chronological forecasts](forward_cases.csv) · [Round-by-round sensitivity](trajectory.csv)
* [Archive audit](coverage.json) · [53 remaining mainshocks](coverage.csv) · [Register and score a new panel](../../m4binary/EXTERNAL.md)
