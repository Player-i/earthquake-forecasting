# Weekly M4+ aftershocks on active sequences

**Keep USGS as the operational reference.** The new search reduced extreme forecasts, yet it lost to USGS on the later 22 weeks and trailed its own starting model overall. The small historical sample cannot support a superiority claim. The two previously frozen models both scored well on one newly verified quiet week.

[Four-page research brief](M4-chronological-review.pdf) · [Reproduce the study](../../chron/README.md) · [Selection protocol](../../chron/PROTOCOL.md) · [Future testing](../../chron/FUTURE.md)

## 1. Frozen predictions on a newly obtained USGS catalog

We verified the **November 5–12, 2026** forecast for California sequence ci41572064. Both boundaries are at 19:00 UTC. One M3+ aftershock had occurred by the issue cutoff. **No M4+ earthquake occurred within the target during the week.** The full-data round-29 and binary round-25 models were fixed before checking the outcome.

| Forecast | M4+ probability | Probability assigned to no M4+ | Gain over USGS |
|---|---:|---:|---:|
| Issued USGS | 3.407% | 96.593% | reference |
| Round 29 | 0.6164% | 99.3836% | +2.89% |
| Binary round 25 | 0.00175% | 99.99825% | +3.53% |

The extremely low binary prediction was rewarded here. A single quiet week cannot establish that such confidence is warranted or tell us how well the models anticipate an M4+ event. We kept this result separate from all training, validation and model choices. The newly developed candidate has no independent score.

Direct USGS requests returned HTTP 403 and the cloud network configuration denied access. We obtained the [issued USGS product](source/1793903858674.json) and [ANSS ComCat response](source/ci41572064.csv) from a separate [December 10 archive](https://github.com/tjnewton/llm-aftershock-forecast/tree/fa7388d1d9da2fa06257f6b9c1810a29da1f144e/data/raw/snapshots/20261210T2355Z/catalog). The forecast hash matched the earlier release. The catalog arrived 28 days and almost five hours after week end. Its 16.9 km query covered the entire 10 km target despite the change in center. All five returned records passed the coverage, identity and time checks. The M3.0 catalog threshold covers the M3.95 cutoff for rounded M4+ scoring. It does not cover the full M2.95 cutoff for M3+.

The Alaska case lacked a qualifying mature catalog. The original two-case comparison remains pending. This separate retrospective check covers one of the two. The cases had previously appeared in an aggregate study of other forecasts. This is no substitute for a prospectively registered cohort.

[Predictions before verification](autumn.json) · [Archive scope](source/PLAN.md) · [Source hashes and URLs](source/manifest.jsonl) · [Query metadata](source/ci41572064.meta.json) · [Verification record](archive.json) · [Single-case scores](archive.csv)

## 2. Chronological development results

The common historical panel includes 47 active mainshocks, eight with an M4+ event in the following seven days. The earlier 25 start from December 2024 through November 2025. December 2025 stayed excluded. The later 22 start from January through September 2026 and include five M4+ weeks.

| Model or procedure | Gain, 47 weeks | Descriptive 95% interval | Brier, 47 weeks | Gain, later 22 |
|---|---:|---:|---:|---:|
| Issued USGS | reference | — | 0.08421 | reference |
| Starting Southern California ETAS correction | +3.11% | −8.68% to +15.82% | 0.07403 | −1.13% |
| Round-29 procedure rebuilt through time | +4.05% | −5.83% to +14.58% | 0.07594 | −1.16% |
| Binary round-25 procedure rebuilt through time | −22.67% | −48.74% to +6.66% | 0.10366 | −40.41% |
| New 30-round procedure | **+0.77%** | **−11.18% to +12.69%** | **0.08461** | **−3.03%** |
| New weights held fixed from January 1 | — | — | — | −1.85% |

The new procedure's gain on the later 22 has a 95% interval from −24.39% to +21.05%. Using January weights trained on the 23 outcomes then eligible gives −23.07% to +22.90%. Relative to the starting correction the new procedure lost 2.27% across all 47. Lower Brier loss is better. Finer numerical integration gave a gain over USGS of 1.78% on the same cases. We kept the original resolution for the primary analysis.

The two older procedures were refit using only prior eligible labels at each cutoff. Their hypotheses were informed by earlier research. In particular, the binary replay also reconstructs its round-29 starting predictions at each historical issue. The [earlier binary study](../m4binary/README.md) used a previously selected round-29 base. Its roughly 31% development gain was measured on the same cases used to choose the model. Neither that fit nor the two chronological replays estimate the actual frozen models' prospective advantage.

[Per-week predictions and outcomes](cases.csv) · [Scores](scores.csv) · [Paired comparisons](contrasts.csv) · [Calibration](calibration.csv) · [Probability bins](bins.csv)

## 3. What improved and what failed

* The binary replay assigned a probability below 1% or above 99% on 40 weeks. The new procedure did so on zero. Its logistic calibration slope was 1.04, compared with 0.29 for the binary replay. An ideal slope is 1. These estimates are noisy with eight positive weeks.
* The new procedure expected 8.40 positive weeks against eight observed. USGS expected 11.39. Four outcomes received less than 5% probability in the binary replay and none did in the new search. Worst log loss fell from 6.58 to 2.55, still above USGS at 2.11.
* The new procedure gained 3.41 natural log units on the 39 negative weeks but lost 3.05 on the eight positive weeks. For us7000srjx an M4+ occurred. USGS issued 47.61%, the new procedure 7.80% and the binary replay 0.19%. Omitting the single most favorable case changes the new overall gain to −1.83%. All cases remain in the primary comparison.

## 4. Why the 50% goal is out of reach on these data

For each week use the probability q assigned to the observed outcome, equal to p if an M4+ event occurred and 1 − p otherwise. We clip issued event probabilities to [0.000001, 0.999999] for log scoring. The score ratio is exp(mean(log(q_model) − log(q_USGS))). A ratio of 1.50 means a 50% gain. CSV files report ratios. The tables show percentage changes.

Every q is at most 1. Thus the absolute upper bound on the ratio is the reciprocal of the USGS geometric mean probability. Clipping only lowers the achievable bound. To reach 1.50, USGS must assign at most two thirds on this measure.

| Historical sample | USGS geometric mean | Perfect-information upper bound | Best proposal chosen separately after each outcome |
|---|---:|---:|---:|
| All 47 | 75.49% | +32.47% | +20.01% |
| Later 22 | 68.23% | +46.56% | +26.44% |

The final column bounds every probability mixture of the starting model and the 30 proposals. It assumes advance knowledge of each outcome. Even that cannot reach the earlier 30% target with this library. More tuning on the observed weeks cannot reach 50% with any model. Selecting only weeks in which an M4+ occurred would change the task and remove the cost of false alarms.

## 5. How the comparison was protected

We used a fresh GPT-6.3 Astra agent for each of the 30 fixed formulas. Drafting could run concurrently. Agents received an [issue-time feature definition](../../chron/AGENT.md) and their own hypotheses. The [plan](plan.json) fixed the proposals, order and selection rule before this evaluation. We applied each step sequentially and kept every evaluation case. Six proposals were accepted at least once. The complete ledger is for auditing. Choosing the best intermediate score after the fact would invalidate the comparison.

We used the earliest eligible circular USGS weekly release per mainshock at 1–7 days, indexed before launch. Activity means at least one reported M3+ aftershock at the catalog cutoff. The event is any earthquake of raw magnitude at least 3.95 in the original circle and inclusive depth range during the seven days beginning at launch, excluding the end instant, mainshock and aliases. Both sides share the forecast target, region and period. Missing event-level histories were approximated from issued counts. Exact parity with the internal USGS inputs is unverified.

The starting Southern California model was trained through 2013. For each issue, eligible training weeks ended at least 28 days before its catalog cutoff. The new model never uses issued USGS probabilities or any held-out outcome to choose its weights. It mixes probabilities and retains an anchor weight of at least 2/(n+2) on the starting model. A change requires both observed classes, improvement after removing the most favorable training case and no increase in training Brier loss. The weights are rebuilt at every cutoff. The November 2026 [historical archive](https://sciscape.io/p/06f1084f1a744733582e3a63a15947e064177f533a4b86e4f26b2d410d2df3b2) can contain later catalog revisions. The 28-day rule approximates availability. True historical vintages were unavailable.

Paired percentile intervals use 20,000 resamples of groups with overlapping times and circles. All 47 groups are singletons. The intervals hold predictions fixed, omit model-selection uncertainty and cannot establish independence. The archive was already studied. These safeguards reduce overfitting risk but cannot eliminate it.

[30 proposals](proposals.csv) · [Issue-time predictions](issue_only.csv) · [Sequential round log](rounds.csv) · [Training histories and weights](weights.csv) · [Frozen recipe](weights.json)

## 6. Decision for a future study

After all 47 historical outcomes matured under the study rule, the frozen research candidate assigns 4.08% weight to the starting forecast and 95.92% to [round 11](../../chron/r11.py), a correction for improving detection near magnitude 4. The chronological scores above describe changing weights. They do not estimate performance of this final fixed mixture on a new cohort.

Retain USGS and the original Southern California forecast as references. Preserve a complete calendar of eligible first releases, timestamp each active forecast independently before its start and verify every registered case after maturity. Keep reserved studies separate. The [prospective workflow](../../chron/FUTURE.md) has passed synthetic tests. No prospective collection or external registration has occurred. A 50% improvement or absence of overfitting cannot be claimed.
