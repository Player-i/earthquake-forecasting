# M5+ escalation • closed evaluation

Keep this package separate from development. The two comparisons use different periods and geographies. The second assesses the locked correction on data reserved before the first comparison. The first assessment was scored before the nine proposals were written. The researchers saw its results, while contributors received the blind contract alone. Neither evaluation entered the fitting code, the selection workspace or the choice of mixture weights. These safeguards reduce the risk of overfitting but cannot rule it out. Do not reuse the assessments to choose a forecast.

| Primary comparison | Cases | M5+ | Log loss reduction vs upgraded ETAS | Paired 95% | Paired 97.5% |
|---|---:|---:|---:|---:|---:|
| Frozen triggering chain on EMSC extension | 732 | 7 | −0.065% | −0.742% to +0.831% | −0.838% to +0.980% |
| Locked correction in Mexico, Chile and Peru | 1,254 | 2 | +1.188% | −1.922% to +2.393% | −3.007% to +2.489% |

**Decision.** Keep upgraded ETAS as the reference. The first result does not replicate a gain. The locked correction is a candidate for future testing. Its probabilities rose from 0.304% to 0.312% in the Chile crossing and from 0.960% to 1.101% in the Peru crossing relative to ETAS. It did slightly worse in aggregate on non-crossings. No method caught either positive in its top regional decile. The 1.70% reduction relative to the chain on transfer is secondary. No comparison here is against USGS operational forecasts.

### Reproduce reported comparisons without development files

From the evaluation release root, run these commands using Python and NumPy. The standalone checker uses a separate implementation. It verifies the tables, including all intervals. The local source audit described below checks how the inputs were created.

```sh
sha256sum --quiet -c SHA256-evaluation.txt
python -B results/cascade/evaluation/check.py
python -B results/cascade/evaluation/sensitivity.py
```

- Each anonymous.csv contains randomized case numbers, region, seed quarter, two subset indicators, predicted probabilities and a binary target. No raw event identifiers are supplied. The chain forecast is Pulse f07. Base is its full upgraded ETAS parent. The locked correction appears only in transfer.
- Each scores.csv gives expected positives, mean binary log loss in nats, mean Brier score, total positive and negative loss contributions, comparable-pair weighted within-region AUC and regional top-decile results. Slots round up separately in each region. Ties at the boundary split the available slots. Empty AUC means there are no comparable pairs.
- Each effects.csv reports 100 × (1 − loss / base loss) or an absolute difference in AUC. The primary interval uses 20,000 draws with replacement from nonempty area-quarter blocks including zero-hit quarters. Calendar sensitivity resamples entire quarters. Ranking uses quarter resampling within each region and drops draws without comparable pairs. The 97.5% marginal intervals allow for the two primary comparisons. Other rows are descriptive. With so few positive clusters, percentile intervals may have poor coverage.
- Each predictions.json records hashes of the protocol, prediction inputs and locally saved predictions before label calculation. The transfer receipt includes the selected model hash. The labels.json records bind those receipts to the anonymous outcomes. These checks establish file consistency. They are local records without an external timestamp.
- The single subset has one aftershock in the first 48 hours. All seven EMSC hits were among 559 such cases. Neither the 173 remaining cases there nor the 289 remaining cases on transfer had an M5+ hit. All nine positives have no observed second generation of triggering. Timing, reporting and other fitted differences can still change chain predictions.
- The disjoint subset avoids active disks in overlap_geometry.csv, which stores the earlier worldwide forecast coordinates and intervals from regional.evaluate.geometry. That filter can depend on later activity, so use only as a sensitivity. No model was fit or chosen with it. Only four positives across both samples lie outside those earlier windows.

### Dependence and catalog coverage

Sensitivity.csv reports changes without each area, comparing the same predictions with no refitting. The frozen reduction ranges from −0.371% to +0.259% when omitting one area. The locked reduction ranges from +0.951% to +1.650%. Mexico furnished 1,077 cases and no crossings. Chile had 78 and one. Peru had 99 and one. These results give little precision for inferring the frequency of escalations or their ranking.

The proximity.csv group IDs are exploratory. We joined seeds within 100 km and 30 days, including transitive links, separately in each stage. The seven EMSC positives occur in three of 332 groups. Five belong to one Red Sea group. The transfer positives occur in two of 142 groups. This describes clustering at one scale. It is neither a physical declustering algorithm nor a count of independent earthquakes. Active observation and target disks were checked for non-overlap within and across stages.

A post-analysis coverage audit found a 454-day gap in the filtered IGP extract between 31 December 2023 and 30 March 2025. No observation or target window crosses it. Excluding all eight Peru cases after the gap leaves a 1.204% gain. Excluding Peru entirely leaves 1.103%. The Chile extract has records on all 366 days in 2024 and the Mexico extension on all 273 days. The EMSC archive has worldwide records on every day in scope. Local completeness and real-time availability remain unknown. The data come from EMSC/CSEM via TheShelterApp (CC BY 4.0), IGP Peru (ODC Attribution), CSN Chile through a public archive, and SSN Mexico. The accompanying source notes give attribution, transformations and links. Magnitudes have different reporting conventions.

### Optional replay with local catalogs

Use a disposable, separate evaluation workspace containing the full upstream development prerequisites described in cascade/README.md. Keep the scored release outside it. Recreate the external catalogs there. Copy only overlap_geometry.csv into results/cascade/evaluation. Start without replication or transfer subdirectories. The protocol and code are frozen in the development archive. Run from the repository root with QUAKE_ROOT, QUAKE_WORKDIR and single-thread environment set as in the development instructions.

```sh
python -B -m cascade.replay replication
python -B -m cascade.score replication
python -B -m cascade.search audit
python -B -m cascade.transfer
python -B -m cascade.score transfer
```

Compare anonymous outcomes and receipts to the release. The local audit needs the replay intermediates. Copy audit_local.py into results/cascade/evaluation, set PYTHONPATH to the current repository root, and run python -B results/cascade/evaluation/audit_local.py. This independently recomputes all weekly binary labels, checks joint separation, rebuilds proximity IDs and compares the original Pulse predictions on replication and CLI output on transfer. In the study environment both sets of forecasts matched exactly. The distribution omits issues.csv, history.csv and probs.csv, which are rebuilt by replay. No tests or research forecasts here establish readiness for warnings.
