# Forecasting which active sequences escalate

**Recommendation.** Retain the ten-network model as the benchmark for future experiments. The new model improved M4+ loss relative to that model, but its improvement in M5+ ranking during development did not transfer to the two new networks. The 50-fold target remains unmet. This research does not support issuing warnings.

[Three-page brief](Ranking-brief.pdf) · [Scores](scores.csv) · [Paired comparisons](comparisons.csv) · [Within-network ranking](within_network.csv) · [Historical comparison](archive_check/comparisons.csv)

## What we measured

Among active sequences that remained below a threshold through 48 hours, estimate the probability of reaching it during the subsequent seven-day forecast. The week begins at the next full UTC hour strictly after 48 hours. A gap event falls outside the target. Each sequence has at least one M3+ aftershock in the seed disk during observation. Each magnitude threshold uses reported magnitudes with a 0.05 offset for binning. A sequence can contribute to multiple rows. Quiet weeks count. The primary score is mean binary log loss with probabilities clipped to [0.000001, 0.999999]. The ratio of reference loss to new model loss must reach 50 on each paired first-crossing task with both outcomes represented. This requires a 98% reduction.

The retrospective test covers 243 sequences from western China in 2017–23 and 948 in the Philippines in 2019–25. The networks were absent from training and selection of the learned correction. Their earlier data informed local ETAS and the rule for transferring the ten-network model. Raw past observations could enter later histories without adjusting weights. Reconstructed catalogs may include later revisions. Mirrored reporting, coverage, magnitude scales and depths differ across networks. A geographic and temporal overlap screen cannot prove that every physical earthquake is new to previous worldwide research.

Eight agents each supplied one proposal without test feedback. All 24 proposed step sizes are recorded in the separate development release. Three proposals passed. The mixture assigned 18.75% to the previous model, 6.25% to a pairwise logistic correction, 25% to an update balancing networks and 50% to a matched-pair ranking update. In 6,851 eligible forward development cases with 50 M5+ crossings, within-network AUC rose from 0.818 to 0.831 and loss fell from 0.03597 to 0.03543. The development years had also informed earlier model choices. These are selection diagnostics. Fresh agents and withheld outcomes limit some biases but cannot rule out overfitting.

The model and 11 references produced all 1,191 forecasts before extraction of the outcome labels. All predictions replayed exactly before scoring. The SHA-256 of [prediction_lock.json](prediction_lock.json) is 8a398620961b097b7346a14191b87a1cc628d2e66a07243833e374a47fdab129. The [outcome record](label_lock.json) includes that digest. Internal hashes establish file identity and provide no external timestamp. No tuning used these outcomes. Retire both test periods from future selection.

## Results of the new test

Positive reduction means lower loss for the new model. Parentheses give paired 95% percentile intervals from 20,000 network-quarter block samples. The matched reference is a penalized calibration of local temporal ETAS with the same measured history, additional cluster and background summaries, development cases and regional transfer rule. A second reference applies spatial ETAS fitted in Southern California. Each raw ETAS fit on the new networks reached the upper limit of 0.99 for the branching parameter. The Philippine fit had just 19 verification events in its training sample. Treat the raw ETAS comparison cautiously.

| Target | Crossings / eligible | Expected | Mean loss | Reduction vs matched ETAS | Reduction vs previous model | Reduction vs offline Bayesian RJ |
|---|---:|---:|---:|---:|---:|---:|
| M4+ | 36 / 611 | 30.44 | 0.17854 | 0.77% (−2.35 to 3.84) | 2.81% (0.25 to 5.35) | 27.41% (16.69 to 35.69) |
| M5+ | 16 / 1,035 | 7.62 | 0.07622 | 1.01% (−4.27 to 6.84) | −0.30% (−3.23 to 3.18) | 16.51% (7.11 to 25.05) |
| M6+ | 2 / 1,156 | 0.82 | 0.01337 | 2.44% (−104.64 to 7.57) | −4.11% (−4.79 to 10.64) | 3.40% (−89.26 to 6.78) |

The M5+ gain over matched ETAS came from lower loss in quiet weeks. In weeks that escalated, matched ETAS scored better in aggregate. Removing the most favorable network-quarter reverses the small overall advantage. Averaging network losses equally changes the reduction to −0.76%. The Philippines contributed 13 crossings from 846 eligible cases against 6.39 expected, with a 1.99% loss reduction. Western China had 3 from 189 against 1.23 expected, with a 3.71% increase. Dropping cases with known intersections with previous study windows leaves 10 crossings from 900 and a 5.40% reduction (−0.30 to 15.80). The overlap filter may depend on later activations, so this is a sensitivity analysis. Among 424 sequences already at M4+ and still below M5+, 10 crossed M5+ and the reduction against matched ETAS was 1.95%.

Within each network compare every crossing with each quiet week, giving ties half credit. Combine by pair count. The M5+ AUC was 0.716 for the candidate, 0.723 for the previous model and 0.692 for matched ETAS. The paired AUC differences were −0.007 (−0.043 to 0.036) and 0.024 (−0.027 to 0.096). At a 5% quota within each network, the candidate found 4 of 16 crossings and matched ETAS found 2. At a 10% quota the candidate found 5 and ETAS found 7. With one pooled 5% quota both found 4. Ranking cutoffs are retrospective diagnostics. M6+ had only two observed crossings. In 2,683 of the 20,000 resamples there were no comparable M6+ pairs. Intervals exclude such draws. None of these intervals adjust for multiple comparisons or all possible seismic dependence.

## Offline agency algorithm and historical check

The Bayesian Reasenberg–Jones reference applies an OpenSHA calculation with a fixed M3 completeness level, observing the seed and 48-hour M3+ count. Fifteen synthetic probabilities were checked against Java. The operational USGS service may use different regions, catalog versions, completeness assumptions, issue times and model choices. We could not obtain new eligible time-stamped USGS forecasts for these sequences. [Additional source checks](agency_sources.json) yielded three fixtures for mainshocks already above all three thresholds and a partial factsheet without the required fields. This leaves the comparison with actual USGS escalation forecasts unresolved.

As a secondary analysis we applied the same Bayesian calculation to the original histories of four studies. Each study retained its own frozen forecasts. The resulting 27,356 cases span 12 networks. The second page of the brief shows separate estimates for each study. The historical table includes this new test, so it adds no replication of the new model in other regions. Pooled M5+ loss decreased by 8.68% (5.18 to 11.85) against Bayesian RJ, with 132 crossings among 26,106 eligible cases. Within-network AUC was 0.689 for the frozen forecasts and 0.691 for Bayesian RJ. After filtering earlier overlaps, M5+ loss decreased by 4.81% (0.06 to 9.08) on 67 crossings among 24,915 cases. Only three M6+ crossings remained. The historical and primary bootstraps order blocks differently, causing slight Monte Carlo variation.

## How much does the choice of ETAS reference matter?

The secondary [cross-study sensitivity](archive_check/sensitivity.csv) uses the archived probabilities from each model's original study. We compared the versions of temporal ETAS calibrated on the available development history in each study, the corresponding transferred spatial ETAS forecasts and the offline Bayesian calculation. The temporal ETAS names in original study order are calibrated, context_etas, full_etas and matched. The first calibration uses local temporal ETAS plus network effects. Later comparisons add background, depth and cluster features as the models begin using them. These calibrations and models differ. All historical comparisons are descriptive and share cases with the primary test.

For M5+, relative to calibrated ETAS, mean loss across the combined cases fell from 0.029863 to 0.028326. Ten of twelve networks had lower loss. Across all cases this is a 5.15% reduction (2.91 to 7.47 using network-quarter blocks, 3.44 to 7.55 using entire networks). Averaging losses equally by network yields 4.52%. Omitting Greece reduced the gain to 4.39%, omitting Japan raised it to 5.48%, and every other single-network removal lay in between. M5+ concordance rose from 0.646 to 0.689. The disjoint subset had 7.07% lower loss than calibrated ETAS. The comparison with spatial ETAS gave 7.15% lower loss across all eligible records.

The three historical pooled reductions against the corresponding calibrated ETAS comparisons were 1.50%, 5.15% and 12.84% for M4+, M5+ and M6+ respectively. With 19 M6+ crossings and just three in the disjoint subset, the highest magnitude still has weak evidence for generalization. The sensitivity analysis uses its own reproducible 20,000 draws at each level. Tiny numerical differences with the other tables reflect different Monte Carlo draws. Case numbers in [etas_probabilities.csv](archive_check/etas_probabilities.csv) align with archive_check/paired.csv.

## Can probability recalibration alone reach 50×?

A [separate calculation](rank_limit.csv) needs no fitting. In a pair with an observed crossing assigned probability p and a quiet case assigned q ≥ p, any order-preserving update keeps p × (1 − q) ≤ 1/4. The combined negative log score of these cases is at least log(4). Restricting pairs to the same network lets each network have its own correction. Using each case only once gives a lower bound on the total loss for that threshold. We found 29, 16 and 2 such disjoint pairs for the new model. A 50× reduction relative to matched ETAS could allow at most 1, 1 and 0 respectively. All twelve candidate and reference rankings fail this necessary condition even with perfect scores on the remaining cases. This bound applies to these rankings on these data. It cannot rule out models that change the ordering or predict a future test.

## Verify the release

Run these from the assessment archive root. The last two Python checks use NumPy, tested with version 2.5.3. The other Python checks use only the standard library. The scripts need no model training, acquisition or raw catalog records.

```sh
sha256sum --quiet -c SHA256-evaluation.txt
python -B ranking/audit.py --scores-only
python -B results/ranking/evaluation/check_rank.py
python -B results/ranking/evaluation/archive_check/verify.py
python -B results/ranking/evaluation/rank_limit.py
OPENBLAS_NUM_THREADS=1 python -B results/ranking/evaluation/check_intervals.py
OPENBLAS_NUM_THREADS=1 python -B results/ranking/evaluation/archive_check/etas.py
```

[anonymous.csv](anonymous.csv) and [archive_check/paired.csv](archive_check/paired.csv) contain shuffled case-level projections and labels for score verification only. The projections use different case numbers. The first has both primary first crossings (cross) and weekly exceedance (any) including repeats. The underlying reported magnitudes determine the below flags for eligibility. [diagnostics.py](diagnostics.py) recreates [ranking.csv](ranking.csv) and [exploratory_omissions.csv](exploratory_omissions.csv) from the first projection. [equal_networks.csv](equal_networks.csv) averages losses by network. The lock files also reference unreleased raw data in the working research environment. Separate development instructions cover catalog acquisition and model replay. Keep this assessment archive out of model development.
