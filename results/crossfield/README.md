# Weekly M4+ aftershocks | Cross-domain calibration

**Keep USGS as the operational reference.** The new model made fewer high-confidence errors in a separate catalog replay. It lost to USGS on the later historical forecasts and on the weeks with M4+ events. The evidence does not justify deployment or a claim of 30% superiority.

[Two-page brief](M4-crossfield-review.pdf) · [Full scores](scores.csv) · [Twelve rounds](rounds.csv) · [Frozen Python correction](../../crossfield/portable.py) · [Replication](../../crossfield/README.md)

## What counts as success

Forecast any reported M4+ aftershock over seven days, with the USGS convention of raw magnitude ≥3.95. Activity means at least one M3+ aftershock **before** the forecast cutoff. Include quiet weeks. We retained the paired binary log score used for the previous M4+ studies. Each forecast gets credit for the probability it gave the outcome that occurred, either p or 1 − p. The gain equals the ratio of geometric means across the same weeks, minus one. Both use the same 0.000001 probability floor. Lower Brier loss means smaller squared probability error.

## Issued USGS benchmark

[All 47 cases](issued_cases.csv) match the previous clocks, circles, depths, issued risks and labels. These historical results were already known. No newly issued forecast qualified for this comparison. The comparison evaluates the new recipe once. The 521 catalog forecasts below add zero USGS forecast pairs.

| Forecast | Gain on 47 weeks | Paired 95% interval | Brier loss | Gain on later 22 |
|---|---:|---:|---:|---:|
| USGS | reference | — | 0.08421 | reference |
| Original learned ETAS | +3.11% | −8.68% to +15.82% | 0.07403 | −1.13% |
| Previous learned ETAS and Omori blend | +2.52% | −5.54% to +11.07% | 0.07589 | −1.61% |
| New correction | **+0.76%** | **−7.02% to +8.33%** | 0.08207 | **−3.96%** |

The earlier 25 weeks had three M4+ outcomes and a gain of +5.10%. The later 22 had five events and yielded −3.96% (−17.91% to +10.51%). The new correction expected 9.87 event weeks overall. USGS expected 11.39 and eight occurred. Relative to USGS the candidate gained 2.289 total log-score units on 39 quiet weeks and lost 1.935 on the eight event weeks. That corresponds to +6.04% and −21.48% within those groups. These groups depend on the outcome, so they diagnose errors and cannot define a fair selection rule. Removing the most favorable week changes the pooled gain to −1.02%.

Even an oracle assigning probability one to every realized outcome could gain only 32.47% on these 47. A 30% gain would require a 98.14% geometric mean probability on the realized outcomes. This ceiling is specific to these forecasts. It can change on future sequences. The [earlier 31% development result](../chron/README.md) reused the model-selection data and does not satisfy the goal.

## Separate 2025–26 catalog check

The [held-out replay](validation_cases.csv) tests the change from our previous frozen blend, labeled `p`. It contains no issued USGS probabilities. The 521 retained mainshocks have distinct IDs and nonintersecting space-time histories and target windows. That check cannot guarantee statistical independence across faults or regions. The [screening log](test_screen.json) includes calendar, activity, neighboring trigger, reserved region, identity and prior-forecast exclusions.

| Sample | Weeks | M4+ weeks | Gain over previous blend | Paired 95% interval |
|---|---:|---:|---:|---:|
| All | 521 | 77 | **+0.85%** | −0.18% to +1.96% |
| 2025 | 301 | 43 | +0.52% | −0.79% to +1.98% |
| 2026 | 220 | 34 | +1.31% | −0.31% to +3.09% |
| Mainshock M≥4.95, both periods | 168 | 43 | −0.83% | −2.12% to +0.52% |

The new correction gave the realized outcome less than 5% probability in **2 weeks, down from 16**. Brier loss fell from 0.10027 to 0.09854. Estimated M4+ weeks rose from 62.35 to 76.92. The aggregate conceals opposing errors. The correction expected 47.61 in 2025 and 29.30 in 2026, against 43 and 34 observed. It gained 18.24 total log-score units on event weeks and lost 13.83 on quiet weeks. Removing the single most favorable case left +0.72%. Its performance weakened on the larger mainshocks and the issued panel. Of the 47 issued forecasts, 35 have mainshocks of M≥4.95. Only 168 of 521 replay cases meet that threshold.

## How the search was constrained

Twelve separate agents each wrote a fixed formula from [the same issue-time feature specification](../../crossfield/AGENT.md). We evaluated them sequentially using the [fixed procedure](../../crossfield/PROTOCOL.md). We used 2014 as the initial training period and generated [1,626 earlier-year predictions](forward.csv) for four subsequent development years. Only targets mature at least 28 days before each January cutoff entered each fit. Each addition had to improve both source eras, hold up across years, preserve Brier loss and still help after deleting its strongest case. The starting blend used some 2022–23 data in an earlier study, and all four years influenced selection. The +1.31% development gain is descriptive.

Two proposals survived. We refit the formula on 2,054 development cases with 321 M4+ outcomes. The final mixture weights probabilities as follows.

* **50%** for an adaptation of [Firth regression with intercept correction](https://doi.org/10.1002/sim.7273) from rare-event clinical prediction. The model adjusts the starting log odds using a regularized slope, mainshock magnitude and early M4+ counts. Intercept correction aligns its mean risk with the training event rate.
* **25%** for a [weather forecasting approach](https://github.com/cran/ensembleBMA/blob/master/R/fitBMAgamma0.R) adapted from Sloughter and colleagues. It separates zero early M4+ counts from the effects of cube-root-transformed M3+ and M4+ counts.
* **25%** for the previous fixed blend of 25% learned Southern California ETAS and 75% Gamma–Poisson Omori.

The [ledger](rounds.csv) includes the ten rejected proposals, among them [beta calibration](https://proceedings.mlr.press/v54/kull17a.html), reliability, insurance, ecology and epidemiology models. All 50 numerical fits across the folds and full refit [reported convergence](optimizers.csv). We authenticated prior issued snapshots for 46 cases. Only 22 met all [day-one history checks](history.csv). The retained proposals use no first-day feature, so suppressing that input left both panels unchanged.

## Limits and next decision

The transfer estimates missing event times and locations from early counts. It matches the issued decision window but cannot reproduce the full operational information available to USGS. The source catalogs include revisions and variable detection of small events. The replay broadens the trigger cutoff from 4.95 to 3.95 to include smaller mainshocks found in the issued benchmark. Its 48-hour observation clock is more uniform than the actual releases.

The [model selection](weights.json) preceded processing of the held-out catalog, and the [forecast record](lock.json) preceded scoring. The records are internal hashes without independent time attestation. The 20,000 paired bootstrap draws condition on fixed predictions and cannot account for exploratory choices, revisions or all regional dependence. No test can guarantee zero overfitting. Repeatedly optimizing against either reported panel would compromise further evidence.

Keep this candidate frozen for a separate pre-start evaluation. The [prospective workflow](../../crossfield/prospective.py) verifies one calendar, first eligible releases, a complete matching inventory and pre-start receipts before scoring. It has passed synthetic checks. No live study has been opened or scheduled. The priority for new research is contemporaneous event histories with verified times, locations and reporting thresholds. Any new model comparison needs a separate untouched period.
