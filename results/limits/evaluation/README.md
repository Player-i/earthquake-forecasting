# Weekly escalation assessment

Start with [the three-page research brief](Limits-brief.pdf). This package contains later outcomes and must stay outside training and selection. The model code, development ledgers and protocol are in a separate release. No forecast was updated after scoring.

## Main findings

The most useful change was adding 35 measures of activity, reporting and aftershock decay to ETAS calibration. The same logistic model trained without those measures is the history control. M4+ log loss fell from 0.12594 to 0.11611 across 550 eligible forecasts. The reduction was 7.81%, with a 95% population-quarter bootstrap interval of 1.47% to 15.73%. It stayed positive when leaving out any one area, ranging from 5.92% to 9.68%. This secondary comparison tests the feature set as a group. It cannot identify detection changes separately from seismicity. The features reduced the summed loss on non-crossings from 36.69 to 26.73 nats, but raised the loss on actual crossings from 32.58 to 37.13.

The prespecified learned blend had 8.85% higher loss than upgraded ETAS at M4+ (95% interval from 1.15% to 18.29% higher). Its apparent 0.15% lower M5+ loss is inconclusive (17.89% higher to 10.63% lower). Equal weighting of the six areas makes the blend 3.18% worse at M4+ and 5.96% worse at M5+. The contrast with the previous triggering model is also mixed. M4+ loss rose 0.74% and M5+ loss fell 0.87%. M6+ had no crossings and cannot measure successful detection. Magnitudes are reported catalog values with the lower edge of each nominal tenth-magnitude bin included.

These six populations are historical, with pre-2017 local ETAS fitting and geographic overlap with earlier studies. Two use the same EMSC source. Some events may also have been seen through other catalogs. Among 722 active sequences, 652 had non-overlapping forecast disks and windows relative to the earlier global geometry. On that subset, 10 of 523 M4+ opportunities crossed, and only one of 632 M5+ opportunities crossed. The ETAS features still lowered M4+ loss by 10.90% relative to history, while the blend had 10.36% higher loss than upgraded ETAS. No distinct evidence about issued USGS forecasts is available under this design. Catalog revisions, missing small reports and different scales limit interpretation. This research should not be used for public warnings.

## How to read the tables

* anonymous.csv contains shuffled case numbers, region, calendar quarter, geometric disjointness, eligibility, probabilities and outcomes. First crossings require below4, below5 or below6 to be true. y4–6 indicate a qualifying event in the seven-day target. All at-risk weeks count, including weeks without a crossing. The start time is the first whole UTC hour strictly after 48 hours of observation. All forecast probabilities were committed and replayed before outcome construction. The two JSON locks refer to full reconstruction files, which are excluded from the review archive.
* model denotes the learned blend, matched the augmented ETAS calibration, history the identical ETAS calibration without the 35 extra features, trigger the previous 50% triggering correction and prior the frontier parent. Additional controls include local temporal ETAS, simpler calibrations, regional estimates, a transferred spatial ETAS and two earlier global models. WestAtlantic is a code for the eastern Atlantic and adjacent land, including Iberia and northwest Africa.
* scores.csv and comparisons.csv report cross, any and four_to_five tasks. Only cross is primary. Any includes repeats. Four_to_five restricts to sequences that have reached M4 but not M5. Binary log loss clips probabilities to [0.000001, 0.999999]. A positive reduction means lower loss for model. Hit and quiet gains divide summed improvements by all eligible cases. without_best_block reports the remaining mean difference in nats after removing the most favorable population-quarter. The achieved column refers only to the earlier 50-fold target with both classes. No such success is established.
* equal_networks.csv weighs the six areas equally. time_and_features.csv compares specific model pairs and calendar years. Its positive reductions favor method. Intervals use 20,000 paired draws of area-quarter blocks. Secondary intervals use the same blocks indexed in shuffled case order. The main comparisons also resample common calendar quarters. These intervals omit fitting and model selection uncertainty. Many comparisons and very few events limit generalization.
* calibration.csv gives total loss on hits and non-hits, forecast counts and per-case bias. groups.csv contains the three prespecified issue-time indicators. Single means one early aftershock. Dry means at least 75% of the preceding 104 weeks within 100 km had no M3+ report. Changed means at least a 0.10 absolute difference in smoothed low-magnitude reporting fraction between the preceding 90 days and the preceding 640 days before that.
* within_network.csv weights concordance by comparable pairs within each area. Its intervals resample quarters within areas, discarding draws without pairs. ranking.csv and population_quotas.csv measure the share of hits in the highest-risk fraction, rounding workload upward and splitting ties. exploratory_omissions.csv and concentration.csv examine area and time sensitivity.
* rank_limit.csv records lower bounds on loss under any order-preserving recalibration within each area. For any positive ranked no higher than a negative, the joint probability of their correct outcomes cannot exceed 1/4. Each disjoint reversed pair costs at least log(4) nats. The bound applies to the fixed ordering on this sample alone. No recalibration was fitted.

## Check without source catalogs

Use Python 3.13. The first two scripts use only the standard library. NumPy 2.5.3 was used for resampling. Run checks from the extracted archive root before re-creating any derived tables.

```sh
sha256sum --quiet -c SHA256-evaluation.txt
python -B limits/audit.py --scores-only
d=results/limits/evaluation
python -B "$d/check_rank.py"
python -B "$d/check_intervals.py"
python -B "$d/check_features.py"
python -B "$d/check_concentration.py"
python -B "$d/rank_limit.py"
```

Contains information licensed under the Open Government Licence – Canada. Source credit also goes to INPRES, Geoscience Australia via AusPass (CC BY 4.0), the Northern California Earthquake Data Center, EMSC and the archive maintainers. The development release contains source-specific acquisition and transformation notes. The review files omit original event records.
