# M4+ aftershocks • Alaska verification and catalog development

**Keep USGS as the operational reference.** The new model improved simulated forecasts over the starting model, with uncertainty spanning zero. It trailed the starting model on the previously studied USGS issues. The new Alaska result is one quiet week. No forecast change or 50% claim is justified.

[Two-page brief](M4-Alaska-and-transfer.pdf) · [Alaska scores](alaska.csv) · [Training rounds](../training_week/rounds.csv) · [Historical USGS scores](../training_week/historical_scores.csv) · [Reproduce](../../independent/README.md)

## What is new

The Alaska mainshock aka2026ukynnb already had one M3+ aftershock by the forecast cutoff. The original USGS forecast covered October 17 at 12:00 UTC through October 24 at 12:00 UTC, 2026. We used the exact 10 km circle centered at 64.207° N, 152.746° W. The target was any recorded earthquake of raw magnitude at least 3.95, depths −5 through 700 km, during the half-open week, excluding both mainshock aliases. **No qualifying event occurred.**

| Forecast | M4+ risk | Gain vs USGS on this week |
|---|---:|---:|
| USGS | 3.2210% | reference |
| Frozen round 29 | 5.6361% | −2.50% |
| Frozen binary round 25 | 0.0336% | +3.29% |
| Original Southern California transfer | 6.3192% | −3.20% |
| Earlier 30-round selection procedure, replayed as of the Alaska cutoff | 6.3193% | −3.20% |

The binary model was rewarded for a very low probability. A single non-event cannot validate its confidence. The previously verified [California week](../chron/archive.csv) was also quiet. We kept these separate and used neither for model fitting or selection. The new development candidate has no score on either week. The October 24 cutoff of the previous final mixture followed the Alaska release. We report a diagnostic using its rule with 45 eligible earlier outcomes, excluding the final mixture. The two older selection recipes were developed retrospectively. None of these rows proves a live pre-start forecast.

**Evidence.** Direct USGS access was blocked by HTTP 403. The [issued product](source/1792235834421.json) matches the pre-existing V5.24 digest and earlier archived probability. We applied the [recorded plan](../../independent/PLAN.md) to the [previously frozen forecasts](../chron/autumn.json), [dated diagnostic](frozen.json) and [two catalogs](verification.json). The Alaska outcome had appeared only within a previous aggregate for another forecast in this project. We obtained the outcome from an archived USGS response, without inferring a label from aggregates.

* The [November 24 USGS GeoJSON archive](https://github.com/KarakozN111/Data-Collection-SIS2/blob/04a16ca9d414b4d76262f58008427071f37b069d/data/raw_response.json) contains the complete October global M2.5+ query as reserialized JSON. It reports HTTP 200 with 2,606 unique features, below the 20,000 limit, without a separate count field. USGS generated it after the November 21 maturity date. It is a different extraction from the original V5.24 queries.
* The [Astrorafy December 21 export](https://github.com/Astrorafy/seismic-data-pipeline/actions/runs/50908403592) independently mirrors the same USGS catalog. We checked the artifact digest, reconciliation and partition receipts. Both vintages agreed. They are two checks of one week. The original two-case verification with the original V5.24 responses remains separate.

**Other releases.** We resolved the missing twelfth autumn [product](source/1794339043790.json). It reported zero prior M3+ events and was inactive. In the [December 15 archive](https://github.com/tjnewton/llm-aftershock-forecast/tree/8417592480cfe9dcf6aa5100a1ca912175d280f4/data), 14,230 products represented 260 mainshock IDs. Thirteen remained after excluding previous and reserved IDs. Seven were too early for the final model and two fell inside a protected region. The remaining four had [25 possible releases](discovery.csv) under a broad 23–169 hour metadata screen. All were late. The archive also lacks forecast_data.json payloads. We found no further qualifying cohort. The [screen](discovery.json) establishes availability within these archives only.

## Twelve rounds on a disjoint development catalog

We used 35 [monthly USGS tables](https://github.com/Vaishu2524/quake-pipeline/tree/0c2a46b972c14922c10f7d6cc182331586239e6a/data/events) with 76,088 records. The [protocol](../../training_week/PROTOCOL.md) fixes 48-hour observation histories and seven-day targets in reconstructed circles. After the isolation rule, 385 sequences were used for selection, 23 were in a gap and 148 were reserved for validation. No 2025 or 2026 records entered this experiment. The validation comes from January through October 2024. The source is a later revised catalog. The historical clocks and footprints are simulated and global M3 reporting is uneven. The catalog supplies no contemporaneous USGS probabilities for these simulations.

Each of 12 fresh agents supplied one hypothesis without scores or outcomes. Drafting could overlap. All proposals were fixed before a sequential search required improvements in both 2022 and 2023 after excluding the single most favorable case in each, plus no increase in Brier loss. Only [the first proposal](../../training_week/r01.py) passed. The [fixed recipe](../training_week/recipe.json) combines 75% Gamma–Poisson Omori aftershock risk and 25% of the learned ETAS anchor trained on Southern California through 2013. The larger component estimates future M4+ activity from mainshock magnitude and the first 48 hours of M4+ counts.

| Forecast | Expected M4+ weeks | Observed | Brier loss | Gain vs learned ETAS |
|---|---:|---:|---:|---:|
| Starting learned ETAS | 21.23 | 30 | 0.14549 | reference |
| Uncorrected ETAS | 29.48 | 30 | 0.13978 | +2.85% |
| New candidate | 31.86 | 30 | 0.13757 | +3.48% |

The [148-week estimate](../training_week/scores.csv) has a 95% paired bootstrap interval from −0.80% to +8.14%. The candidate improved total log score by 14.39 nats on event weeks and lost 9.33 on non-events. Two forecasts exceeded 99%. No realized outcome received less than 5%, compared with two for the anchor. Removing the best case leaves +2.85%. Independent reconstruction confirmed the sequences, separation, selected weights, scores and interval. The last training target ended 28 days and 17 hours before the first validation start. No target events appeared in issue counts. Non-overlap cannot guarantee statistical independence or freedom from overfitting.

## Fixed transfer to previously studied USGS weeks

We [locked](../training_week/historical_lock.json) the forecasts before this comparison. The original USGS volume, dates and issue observations were used. Individual aftershock histories were reconstructed from the published counts. Exact equivalence of raw internal data with USGS is unverified. Earlier research had already examined the 47 weeks. This is exploratory, with no further selection or refitting.

| Active sample | Events | New vs USGS | Descriptive 95% interval | Starting learned ETAS vs USGS | Maximum possible |
|---|---:|---:|---:|---:|---:|
| All 47 | 8 | +2.52% | −5.54% to +11.07% | +3.11% | +32.47% |
| Earlier 25 | 3 | +6.30% | +0.20% to +14.70% | +6.99% | +21.19% |
| Later 22 | 5 | −1.61% | −16.03% to +14.31% | −1.13% | +46.56% |

The candidate gained 3.07 nats on 39 quiet weeks, lost 1.90 on eight positive weeks, and expected 9.30 event weeks. Brier loss was 0.07589, against USGS at 0.08421 and the learned starting model at 0.07403. The candidate lost to USGS on event weeks overall. Selecting only weeks with earthquakes would remove the cost of false alarms.

For each forecast let q be the probability of the observed binary outcome. We score exp(mean(log q model − log q reference)), using 0.000001 and 0.999999 clipping. The files report ratios and the tables give percentage changes. Paired intervals resample overlapping time and space groups 20,000 times. They omit earlier selection uncertainty. The USGS geometric mean on all 47 is 75.49%. Even assigning 100% to every correct outcome permits only 1 / 0.7549 − 1 ≈ 32.47% gain. More rounds cannot achieve a 50% gain on these cases. The [future workflow](../../chron/FUTURE.md) describes separate verification for the earlier model. Testing a different candidate requires a distinct, timestamped model lock before issuance.
