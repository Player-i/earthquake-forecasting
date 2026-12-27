# Does a shift in aftershock activity predict escalation?

[Two-page summary](Triggering-brief.pdf) · [Mean scores](scores.csv) · [Paired comparisons](comparisons.csv) · [Rankings](ranking.csv) · [Agency eligibility](agency_eligibility.json)

**Recommendation.** Keep the correction as an M4+ research candidate. Retain the previous model as the benchmark at all three thresholds. No candidate reached a 50-fold reduction in loss. None demonstrated better detection at a fixed 10% review quota. There is no verified comparison here to an operational forecast issued by USGS.

## Experiment

Eight agents each submitted one model without seeing any data, other submissions or performance feedback. These included industrial change detection, transmission chains, renewal after quiet gaps, within-population risk ranking, reporting sensitivity, signal processing, extreme values and nonlinear risk interactions. All passed the input and probability checks. Starting from the ten-source frontier model, we tried each correction at 12.5%, 25% and 50% probability weight in numerical order. Only the transmission-chain model qualified. The frozen blend assigns 50% to its corrected probabilities and 50% to the original probabilities.

The new inputs describe changes in aftershock timing and size, movement of activity after the largest event, evidence of secondary triggering and activity in a surrounding ring. The matched reference fits a penalized logistic correction to local temporal ETAS using the same additional variables, histories and development periods. The history reference excludes the 33 new variables. The prior is the earlier ten-source model. The fixed reference is the unselected average of all eight proposals. All 14 forecast methods use the same forecast windows and targets. Other individual references use the inputs required by their particular algorithms.

The correction used 13,801 out-of-time development rows from ten populations, ending at least 28 days before 2017. The three validation periods covered 7,342 cases including 50 first M5+ crossings among 6,851 eligible. M5+ loss fell from 0.03597 to 0.03563 and within-population AUC rose from 0.818 to 0.826 in development. Chronological validation and fitting the added correction with entire groups of networks excluded limited selection risk. Earlier weights were chosen using overlapping development periods. No new test outcomes entered fitting or selection. Agents can share modeling assumptions. These procedures cannot guarantee absence of overfitting.

We computed the probability of reaching a given magnitude in the first seven-day forecast after observing 48 hours of activity. Each seed had at least one M3+ aftershock in its disk. Verification began at the next whole hour strictly after cutoff. A gap earthquake counted in neither window. A first crossing requires the seed and the complete observed 48 hours to be below threshold. Thresholds use local reported magnitudes of at least 3.95, 4.95 and 5.95. Keep quiet weeks. One sequence may qualify at several thresholds. Mean binary log loss uses probabilities clipped to [0.000001, 0.999999]. A 50-fold reduction requires 98% lower loss and both outcome classes for each comparison.

[Forecast fingerprints](prediction_lock.json) were recorded and every probability was reproduced exactly before extracting [verification outcomes](label_lock.json). The fingerprint of the prediction record is 6aa7f700c271ad374b5d68625f7fc75646a68b88b511f1fead731fd87274b466. These local records establish file identity without external timestamps. The command-line forecaster also reproduced the four exposed methods exactly on the full set of issues and within 7 × 10⁻¹⁸ on 13 reordered cases.

## First-crossing results

Each number in the last three columns is a percentage reduction in mean loss compared with that reference. Negative values mean the candidate performed worse. Intervals are paired 95% percentile estimates from 20,000 samples of population-quarter blocks. The calibrated ETAS comparison is the main same-input test.

| Threshold | Observed / eligible | Expected | New loss | vs matched ETAS | vs previous | vs offline Bayesian RJ |
|---|---:|---:|---:|---:|---:|---:|
| M4+ | 26 / 548 | 32.58 | 0.15188 | 3.73% (0.90 to 7.47) | 1.59% (0.37 to 3.16) | 25.92% (1.47 to 37.11) |
| M5+ | 13 / 897 | 8.43 | 0.07268 | 2.68% (−1.08 to 8.47) | −0.57% (−1.21 to 0.67) | 14.04% (−5.06 to 24.91) |
| M6+ | 2 / 1,000 | 1.61 | 0.01452 | 7.43% (5.25 to 28.54) | −0.06% (−3.74 to 9.07) | −2.22% (−179.29 to 2.80) |

* **M4+.** The matched loss was 0.15776 and the previous model scored 0.15433. Restricting to cases without known intersections with earlier global studies left 17 crossings among 521 and reduced loss by 5.33% against matched ETAS. Adding the change variables to the ETAS calibration itself improved its M4+ loss by 2.30% (0.34 to 5.14).
* **M5+.** The candidate underpredicted crossings. Matched ETAS expected 9.80 and the previous model 8.75. Adding the new variables to the ETAS calibration increased its M5+ loss by 1.40%. Against the calibration without them, the candidate's gain shrank to 1.32%. Filtering earlier overlaps left seven hits in 821 and a 3.79% reduction against matched ETAS (−1.79 to 13.24). Among 349 sequences already at M4+ but below M5+, seven crossed M5+ and loss fell by 4.65% against matched ETAS (−0.34 to 12.42).
* **M6+.** Both observed crossings intersected earlier study windows. Removing overlaps left 879 quiet cases and no crossings. The intervals cannot account for unobserved kinds of large earthquakes. Spatial ETAS, Bayesian RJ and the previous model all had smaller losses than the new model on the full M6+ sample. Do not infer a reliable M6+ advantage.

## How much is better detection?

[Case contributions](concentration.csv) show that quiet weeks provided 95.46% of the M4+ advantage over matched ETAS and 87.06% of the M5+ advantage. Removing the single quarter with the most favorable total gain leaves about 65% and 64% of the overall mean gains respectively. In both checks, performance on the weeks that actually escalated then falls behind ETAS. This exploratory omission did not change model choice. Compared to the previous model, roughly half the M4+ gain came from weeks with a crossing. The new model lost ground on weeks with an M5+ crossing.

[Within-population AUC](within_network.csv) compares positive and quiet cases from the same population and weights eligible pairs equally. The new model ranked an M4+ crossing above a quiet case 81.3% of the time compared with 79.9% for ETAS. At M5+ the figures were 71.7% and 69.5%. Both difference intervals include zero. At M6+ 2,220 bootstrap samples had no comparable pair. [Population quotas](population_quotas.csv) use the highest probabilities, rounding the number of cases up and spreading ties proportionally. At 10% the candidate identified 12 of 26 M4+ crossings and 2 of 13 M5+ crossings, versus 13 and 4 for ETAS. Neither M6+ event appeared in the candidate's top 10%. These are retrospective lists, unsuitable for setting a live alert threshold.

[Order-preserving bounds](rank_limit.csv) count disjoint pairs in which a quiet case received at least as much probability as a crossing. A pair costs at least log(4) nats since p × (1 − q) ≤ 0.25 for p ≤ q. The new model had 23 such pairs at M4+, 13 at M5+ and 2 at M6+. At 50-fold lower loss than matched ETAS the respective pairs allowed are at most 1, 0 and 0. Recalibration alone cannot meet this target on these rankings. No replacement probabilities were fitted.

## Data and generalization

The 100 Iceland SIL cases cover 2017–22. The 97 southern Ryukyu cases come from a geographically excluded part of the final JMA bulletin in 2017–23. The 833 Japanese daily cases use a separate provisional reporting regime from January 1, 2024 through November 29, 2026 UTC. The first 730 days can include earlier final bulletin events in their raw background. The model stays fixed throughout. Local ETAS used pre-2017 histories. Both Japanese fits reached the branching parameter limit of 0.99. The Icelandic fit used 143 training sequences. Iceland had one M4+ crossing. All other crossings came from the daily Japanese population, including all 13 M5+ and both M6+ cases. A good score in the two M5+ populations with zero observed crossings cannot demonstrate sensitivity to escalation there.

These are historical replays. Provisional reports lack some event-type and solution-quality flags, annual coverage may have gaps, and none of the sources reconstructs the revisions actually available at each issue. Local magnitude scales can differ. Geographically separate catalogs may include earthquakes seen by an earlier worldwide dataset. The overlap sensitivity uses historical space-time geometry and may depend on subsequent activations. The blocks do not capture every form of dependence. Intervals make no corrections for multiple comparisons. Retire all scored windows from further tuning.

## The USGS limitation

[Published OpenSHA configuration](https://github.com/opensha/opensha-oaf/blob/287978f775f757f43da83e3bc6b7e4b621189c74/src/main/resources/org/opensha/oaf/aafs/ActionConfig.json) and [normal forecast filtering](https://github.com/opensha/opensha-oaf/blob/287978f775f757f43da83e3bc6b7e4b621189c74/src/main/java/org/opensha/oaf/aafs/ExGenerateForecast.java#L404-L415) show a structural mismatch. The lowest normal mainshock minimum anywhere in that configuration is 3.95. Only the WORLD region intersects our three rectangles and its minimum is 5.95. For matching mainshock magnitudes the first-crossing definition rejects those mainshocks for all three thresholds. The lower intake_mag is distinct from the min_mag filter. Production settings, revisions and analyst overrides could differ. See the [verified geographic bounds](agency_eligibility.json).

[Archive search](agency_sources.json) found no new verifiable issued pairs. Direct ComCat requests returned HTTP 403. Twenty-six [research records](live_markers.json) for seven sequences lacked the published USGS probabilities needed here. The offline Bayesian Reasenberg–Jones calculation uses a fixed M3 completeness level, initial shock and early aftershock count. It cannot substantiate a claim about USGS service performance. An actual comparison of this endpoint needs time-stamped issued or experimental agency forecasts for seeds below each target, with matching catalog snapshots, windows and regions. Any-exceedance forecasts following large mainshocks answer a different question.

## Verification

Run from the separate assessment archive root. The numerical resampling check uses NumPy 2.5.3. The final configuration check requires access to two pinned GitHub files. Alternatively pass a directory with the matching OAF_config.json and ExGenerateForecast.java to check_agency.py. The other checks use only Python's standard library. The raw issue, history and outcome files referenced in the lock records are retained in the research environment. [The shuffled projection](anonymous.csv) contains case-level probabilities and labels for verification, without original catalog records. The assessment archive must remain separate from model selection.

```sh
sha256sum --quiet -c SHA256-evaluation.txt
python -B switch/audit.py --scores-only
python -B switch/quotas.py
python -B results/switch/evaluation/check_rank.py
python -B results/switch/evaluation/check_concentration.py
python -B results/switch/evaluation/rank_limit.py
OPENBLAS_NUM_THREADS=1 python -B results/switch/evaluation/check_intervals.py
python -B results/switch/evaluation/check_agency.py
```
