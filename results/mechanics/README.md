# Global M4+ mechanics evaluation

**Keep the earlier A model for global research and K for the historical counts-only comparison.** The new model missed the 100-fold target. It beat refitted temporal ETAS, had an inconclusive advantage over spatial ETAS, and increased loss by 1.24% against A. The available issued USGS sample remains too small and too familiar to establish a new win.

[Two-page review](M4-mechanics-review.pdf) · [Protocol](../../mechanics/PROTOCOL.md) · [Data and reproduction](../../mechanics/README.md) · [Rounds](rounds.csv) · [Model scores](scores.csv) · [Paired intervals](comparisons.csv) · [Yearly scores](years.csv) · [Coverage](all_coverage.csv)

## What was added

The global series now comprises 4,037 development, 1,427 previously tested and 692 newly evaluated sequences. The separate USGS panel has 47 previously analyzed active decisions. All panels have ID-aligned physical feature and availability tables. The previous 1,427 cases were augmented after scoring and were excluded from the new evaluation.

| Available data | Development | Earlier test | New assessment | Issued |
|---|---:|---:|---:|---:|
| Historical fault mechanisms | 3,964 | 1,407 | 677 | 45 |
| Local fit to static GPS velocities | 2,129 | 763 | 365 | 41 |
| GEM strain grid after release | 539 | 1,275 | 618 | 44 |
| Historical modeled stress | 3,927 | 1,389 | 669 | 43 |
| Released regional stress maps or recent daily GPS | 0 | 0 | 0 | 0 |

The historical mechanism library includes 18,734 pre-2002 Global CMT earthquakes. The 361 ITRF2000 GPS sites and 145,086 GEM GSRM v2.1 grid entries provide long-term deformation context. The derived GSRM fields carry [CC BY-NC-SA 3.0 terms](https://creativecommons.org/licenses/by-nc-sa/3.0/), © GEM Foundation 2014. [Full attribution and transformations](../../mechanics/README.md) are part of the release. The 50,103 regional stress points and 23,053 GPS station-days lacked eligible matches. The static stress estimate uses historical source moments and an assumed receiver fault. This cannot establish current mainshock stress transfer.

## What the nine proposals showed

The round order covered fault styles, GPS reliability, historical stress, partially pooled fault groups, combined GPS and strain, shallow trees, an activity and mechanism correction to cumulative hazard, similarity weighting and confidence calibration. Each came from an independent agent working from the same input specification. A proposal had to improve three of four years, exceed 0.0001 nats mean gain, retain positive gain without its best case, maintain Brier score and leave the previous model at least 25% weight.

Only [round 7](../../mechanics/r07.py) passed in either arm. The 50/50 blend with the parent improved all four development years. On 1,250 forward predictions from 2013–16, A loss moved from 0.38164 to 0.38057 and K from 0.38725 to 0.38575. Development results include model selection and reuse earlier development weights. They cannot certify generalization. The previous parent training covered 2004–16. The correction used 2,331 forward predictions from 2009–16, with a 28-day maturity delay. The [plan](plan.json), [weights](weights.json) and [forecast lock](freeze.json) document the stages. A pandas mask fix preserved the recipe and is recorded in the methods.

## New global assessment

Forecast any M4+ event in the seven days beginning on the next full UTC hour after 48 hours of observations. Active sequences contain at least one in-circle M3+ aftershock in the first 48 hours. Raw 3.95 and 2.95 thresholds account for magnitude rounding. Global models use identical history windows and M3+ events. The temporal ETAS model was refitted globally. Spatial ETAS transfers a Southern California fit. The enhanced temporal ETAS comparator received the same physical data with a fixed ridge adjustment. USGS catalog observations alone are insufficient for an agency forecast comparison.

| Reference | Reference loss | Selected loss | Relative reduction | Paired 95% interval |
|---|---:|---:|---:|---:|
| Temporal ETAS | 0.25263 | 0.22911 | +9.31% | +4.80% to +13.74% |
| Temporal ETAS with all physical predictors | 0.26484 | 0.22911 | +13.49% | +6.92% to +20.66% |
| Spatial ETAS | 0.22957 | 0.22911 | +0.20% | −4.84% to +4.02% |
| Earlier A | 0.22631 | 0.22911 | −1.24% | −2.44% to −0.35% |

The 100-fold goal means binary log loss at most 1% of reference. The challenger reached 1.103× against temporal ETAS and 1.002× against spatial ETAS, whose thresholds were 0.002526 and 0.002296. The earlier A scored 10.42% below temporal and 1.42% below spatial ETAS here. Removing the best individual week reversed the challenger's small spatial gain. Expected event weeks rose from 93.37 to 98.03 with 64 observed. Conditional mean losses improved from 1.26470 to 1.22033 on 64 event weeks but deteriorated from 0.12048 to 0.12809 on 628 quiet weeks. Brier score rose from 0.05825 to 0.05873. These outcomes are consistent with weak generalization. No method can guarantee zero overfitting.

| New subset | Sequences | M4+ weeks | Expected | Selected loss | Temporal ETAS | Spatial ETAS |
|---|---:|---:|---:|---:|---:|---:|
| 2017–21 | 486 | 62 | 78.48 | 0.27288 | 0.29322 | 0.28208 |
| 2024 through October | 206 | 2 | 19.55 | 0.12585 | 0.15688 | 0.10571 |

These are unused retrospective windows, selected from an existing mirror. The first group contained cases omitted because the earlier benchmark required a complete M1+ supplement. The second had 322 eligible triggers before removing 93 prior IDs and 23 intersecting histories or targets. No M≥4.95 trigger remained. At least two exclusions depended on a later trigger in the forecast week. Earlier conflicting triggers may also have needed data beyond cutoff to qualify. This can bias 2024 and the pooled sample toward quiet weeks. Results from 2024 alone have only four quarterly blocks. No model adjustment followed these findings.

The [independent reconstruction](verification.txt) exactly matched all 692 decisions, 2,115 M3+ history rows and weekly labels. A second mirror matched all 206 cases in 2024. Both rely on ComCat and cannot verify real-time completeness. A 30-day geographic exclusion and disjoint observation and target cells limit dependence without guaranteeing independent processes. Catalog revisions, reconstructed data availability, geographic sampling and earlier selection can still bias comparisons. Paired percentile intervals resample 24 UTC origin quarters globally, 20 in 2017–21, four in 2024 or 47 issued IDs, with 20,000 draws. They do not cover model selection, multiplicity or systematic data bias.

## What each data family contributed

Fixed corrections relative to A lowered loss 0.43% for mechanisms (interval −0.21% to +0.96%) and 0.11% for static stress (−0.43% to +0.54%). GPS and grid correction increased loss 3.68%. Combining all three increased loss 3.71%. A [supplementary diagnostic](sensitivity.json) fixed after model selection but before scoring disabled only the selected model’s fault terms at inference. This moved loss from 0.22911 to 0.22899. It offers little evidence for a fault-specific contribution. No diagnostic was promoted. The gain against temporal ETAS cannot be attributed to new physical data.

## Historical USGS comparison

The issued decisions provide only early magnitude counts for our transfer. The comparison pairs the same target regions, weeks and M4+ definitions. Agency inputs and intermediate states are not fully reproducible. On 47 active decisions with eight M4+ weeks, K plus round 7 scored 0.27125 against USGS 0.28116, a 3.52% reduction (−28.43% to +25.97%), or 1.037×. The 100-fold threshold was 0.002812. Transferred ETAS scored 0.25809, so the challenger had 5.10% higher loss. Earlier K scored 0.26676, a 5.12% reduction against USGS. Removing the best week erased the challenger's USGS gain. These same 47 cases had been analyzed before. No newly verified USGS forecast was recovered. The [archive search](usgs/README.md) documents the network errors and inventory checks.

## Audit and reproduction

Run the following from the extracted evaluation archive. See [the methods](../../mechanics/README.md) for versions and acquisition. The first check needs only Python. All model scores use natural logarithms and clip probabilities to [0.000001, 0.999999].

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --quiet -c SHA256SUMS
python results/mechanics/audit.py
python -m mechanics.score
```

For the external catalog replay, set W to a work directory with world/catalog/catalog.parquet from the [parent source instructions](../../globalbench/README.md) and D to the verified mechanics data directory. For the optional second mirror check, provide all ten 2024 files under W/independent/dev matching training_week/catalog.sha256. The lock command reconstructs predictions and requires exact agreement. It never evaluates the labels.

```sh
python -m mechanics.evaluate lock "$W/world" "$D"
python -m mechanics.sensitivity
python -m mechanics.evaluate score "$W/world" fbf461cf4f9eda949c760916980ea81aaa5fe462b8eae9f612a51fa5df86c0be
python -m mechanics.score
python -m mechanics.exclusion_audit "$W/world"
python -m mechanics.extend "$D"
python results/mechanics/verify_catalog.py "$W"
```

The next credible comparison requires unexamined sequences, forecasts logged before verification, and time-stamped source snapshots. Keep all test cases in this release outside future selection.
