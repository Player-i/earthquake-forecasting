# First-48-hour signals against upgraded ETAS

Read [the three-page brief](Pulse-brief.pdf) and [the prespecified comparisons](signals.csv). This archive contains outcomes and must be kept away from training and future selection. It is for historical research. No official USGS forecast is scored here.

### Findings and decision

Keep upgraded ETAS as the benchmark. The 13-round blend had 0.094% higher M4+ loss and 0.166% lower M5+ loss. Within-area AUC was 0.7783 vs 0.7796 for M4+ and 0.7372 vs 0.7400 for M5+. Neither the blend nor the selected feature family met the prespecified criterion for discrimination. No adjusted interval for a planned loss or AUC difference excludes zero.

The standalone family selected in development was f07. It measures the relative strength of possible direct, background and multigeneration triggering using earlier locations, magnitudes and times. Adding it to the same ETAS calibration gave 0.233% higher M4+ loss, and 0.612% lower M5+ loss. For M5+ the unadjusted 95% loss reduction interval is +0.134% to +1.175%. After adjustment for eight comparisons it is −0.042% to +1.491%. A positive reduction favors the added measurements. Within-area AUC changed by +0.0042 at M5+ with an adjusted interval from −0.0093 to +0.0152. At a 10% workload per area the chain model found four M5+ hits. Upgraded ETAS found five.

The lead model's M5+ loss reduction was 0.98% with multiple early aftershocks (7 hits in 419 eligible weeks), and 0.23% with a single aftershock (6 hits in 992). These descriptive splits cannot establish effect modification or a causal chain. All 44 features fitted together produced 0.64% lower M5+ loss but lower AUC and higher M4+ loss. This joint fit was a diagnostic outside the planned comparisons. None of these results justify selecting or refitting on these data.

### Evaluation population

The frozen models were applied to 1,552 active sequences spanning eight geographic rectangles using EMSC reports for 2017–22. The regions did not intersect earlier regional benchmark rectangles. They share a catalog with changing detection practices. Each area used its pre-2017 local fit and a mapping to three training analogs. The upgraded reference and candidates use identical source reports and the same fit protocol. The full-feature architecture is a regularized calibration of historical local ETAS. The previous 722-case assessment supplied no training records, labels or selection inputs. Earlier global benchmarks can contain some of the same earthquakes.

For the secondary non-overlap check 566 forecasts did not intersect the earlier global forecast windows and disks. There were 12 M4+ and one M5+ crossing left. The standalone chain model's M5+ loss was 0.145% higher there. Overlap status can depend on later activity, so this subset is only a sensitivity check. No inference of worldwide independence or reliable M5+ superiority is warranted.

All regions use M≥2.95 reports, depth −5 to 700 km and a seed disk of radius max(10, 10^(−2.44 + 0.59 times seed magnitude)) km. A sequence needs a seed and at least one aftershock within the disk during the next 48 hours. First crossing at target k requires all those events below k−0.05. Forecasts apply to the seven days starting at the first whole UTC hour strictly after 48 hours. The gap is unobserved. Retain all eligible non-crossing weeks. Earlier reports may form future histories. The source catalog is retrospective and can include changes made after the issue time. The results do not establish live forecasting performance or guarantee zero overfitting.

### Reading the tables

- anonymous.csv contains shuffled cases with region, quarter, earlier global overlap flag, single-aftershock flag, below4–6 eligibility, y4–6 outcomes and model probabilities. Never include repeat cases in a first-crossing score.
- matched is upgraded ETAS, model the frozen probability mixture, lead the f07 chain model, joint the all-feature fit and temporal the local temporal ETAS. Each candidate retains the old feature set. None is the previous learned blend.
- signals.csv compares each method directly with matched. Planned rows cover the blend and lead, two thresholds and two metrics. The adjusted intervals are marginal 99.375% percentile intervals for a Bonferroni family of eight. They are approximate, as are all block intervals. The two requirements for supporting a signal are a strictly positive adjusted lower bound for within-area AUC difference and no increase in log loss. A reliable loss reduction also needs a positive adjusted loss bound.
- calibration.csv contains sums of forecasts, losses on hits and non-hits, and effects by group. A group marked single had only one qualifying aftershock before issue. Non-hit means no crossing in the target window, regardless of smaller earthquakes.
- scores.csv and comparisons.csv include secondary tasks. Cross denotes first crossings, any includes repeats and four_to_five covers sequences that already reached M4+ but remain below M5+. Comparisons use the blend as the candidate against each reference. Log loss uses probabilities clipped to [0.000001, 0.999999] and natural logarithms. One minus candidate mean loss divided by reference mean loss gives the reduction. equal_networks.csv gives each area equal weight. Only three areas contributed M4+ hits.
- within_network.csv, ranking.csv and population_quotas.csv describe ranking. Pairs compare positive and negative cases in the same area with half credit for ties. Within-area workloads round up separately and split ties proportionally. exploratory_omissions.csv reports effects of dropping one area.
- Intervals use 20,000 paired population-quarter resamples for loss and quarter draws within each area for ranking. One draw had no M5+ pair and was omitted from that ranking interval. The signal table uses alphabetic region order for loss resampling, while comparisons uses study order and adds a joint calendar sensitivity. Small differences in resampling percentiles reflect draw assignment. The intervals do not include refitting or measure catalog uncertainty.
- The JSON locks identify inputs and predictions by digest. Raw catalogs, event identifiers, full histories, the original forecast files and source-level outcomes are outside this archive. The separate development archive documents full replay. The pinned archive is TheShelterApp/earthquakes-feed, EMSC files before provider fusion. Credit to the European-Mediterranean Seismological Centre and archive maintainers.

### Independent verification

Extract this archive alone. Use Python 3.13 and NumPy 2.5.3. All checks below use just the released projection and summary tables. No training or refitting occurs.

```sh
sha256sum --quiet -c SHA256-evaluation.txt
python -B pulse/audit.py --scores-only
d=results/pulse/evaluation
python -B "$d/check_signals.py"
python -B "$d/check_intervals.py"
python -B "$d/check_rank.py"
```

After reconstructing the full assessment with the development release and raw data in a separate replay copy, run PYTHONPATH=. python -B results/pulse/evaluation/cli_replay.py from the project root. Add --prefix to keep only the first issue in each area with its source rows physically truncated at the cutoff. These checks require the assessment files that the full reconstruction produces.
