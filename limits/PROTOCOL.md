# Transfer, detection and escalation

## Two distinct experiments

1. Use the official development portions of all seven overlapping EarthquakeNPP configurations. At each native completeness cut and M3 or M4 target, combine V3 and calibrated ETAS intensities from the same observations. Forecast each consecutive validation block using only previously completed blocks to select weights. The six blind rate corrections also see past catalog summaries as specified in POINT.md. Begin with V3. Include pure V3 and calibrated ETAS in each simplex. Use negative point-process log likelihood including exposure, normalized by max(30, past target count), plus 0.015 times half the squared distance to V3 weights. Freeze coefficients for each block while allowing causal intensity updates as reports arrive. Compare summed log score with both references including on empty blocks. Report exponential gain per event only if targets exist. Validate the exposure estimates with paired integration streams. Development data have already informed earlier work. This is a diagnostic. Leave all official tests closed.
2. For the independent model run, predict first M4 and M5 crossings over seven days from a seed and its first 48 hours. Include M6 as exploratory only. Follow the screening and overlap rules in switch/PROTOCOL.md. A first crossing requires no qualifying seed or first 48 h event. The forecast week starts at the next strictly later whole UTC hour. Events in the intervening gap do not count. Use the nominal threshold minus 0.05 to handle tenth-magnitude rounding. Require at least one early M3 aftershock, depth from −5 to 700 km, disk radius max(10,10^(-2.44 + 0.59 times seed magnitude)) km, a disk inside the source rectangle and greedy spatial separation for overlapping windows. This target is the reported catalog event. Detection, revision and magnitude-scale effects remain. No guarantee of live availability.

## Weekly search and stopping

Use the frozen frontier parent, earlier development inputs and ten one-shot proposals from isolated agents in numeric order. Include all implementations passing the schema and forecast checks. Train chronological corrections for 2013–2016 with a 28-day embargo. In a second stream exclude networks of the forecast network's parity when fitting the additional correction. Exclusion applies only to this layer. The parent used earlier development data including 2016. Hold 2016 outside the blend fit as a diagnostic with a further 28-day gap. No model choice on these diagnostics or earlier assessment labels. Final proposal fitting uses all ten development sources through the pre-2017 gap.

Start with the parent and solve again after adding each vertex, a mixture of 40% parent and 60% proposal. Clip vertex probabilities to [0.000001, 0.999999]. Enforce nonnegative weights summing to one, shared across thresholds. Average four terms equally across two forecast streams and two targets. Each term includes 95% normalized log loss relative to the parent, weighting halfway between equal cases and square-root population mass. The other 5% uses the logistic ranking loss on same-network positive/negative pairs with differences divided by 0.10 at M4 and 0.025 at M5. Use up to 64 negatives per positive with fixed seed 830159. Add 0.01 times squared distance from parent weights.

Both experiments have convex objectives on fixed forecast vertices. For gradient g and weights w the possible objective decrease to any simplex optimum is at most g·w − min(g), by the tangent inequality. Stop at a numerical gap at most 1e−8 for each final solve. This bounds optimization of the specified past-data objective only. It gives no bound for other hypotheses or future errors. No additional adaptive loop after scoring.

## Weekly evaluation

Keep test records outside training and weight selection. Prior to scoring, prefit one local ETAS on each source's pre-2017 development sequences and choose three development analogs using pre-2017 summaries only. Freeze weights and calculate all forecasts before constructing outcome files. Raw catalog files were acquired and hashed in advance. Later events may enter subsequent histories by origin time. This is a retrospective replay. Use the following six scoring rectangles with dates inclusive, exactly as in data.NEW.

|Code|Years|Latitude|Longitude|
|---|---|---|---|
|Argentina|2024–25|−36 to −21|−70 to −62|
|Australia|2017–22|−45 to −12|110 to 155|
|Canada|2017–22|47 to 70|−141 to −112|
|NorthCalifornia|2021–22|39 to 43|−129 to −118|
|WestAtlantic|2017–22|26 to 46|−33 to 5.9|
|Balkans|2017–22|42 to 49|19 to 30|

The two last areas use EMSC. WestAtlantic is a code for the eastern Atlantic and adjacent land. Boundaries and dates reduce overlap with earlier work. No claim of complete independence across studies or among sequences. Check disjointness from earlier global issue geometry separately. No matching issued USGS comparison is available under this protocol.

Primary comparison is pooled first-crossing binary log loss in nats against ETAS calibrated with the same reports and new features. Also compare with the parent and previous triggering blend, and ablate the 35 new features from calibrated ETAS. Keep all no-crossing weeks. Report separately losses on hits and non-hits, counts, equally weighted populations, region and calendar sensitivity, Brier scores, within-region concordance and top 1%, 5%, 10% workloads. Check single early aftershock vs multiple, and dry vs busier source histories. Use 20,000 paired population-quarter resamples, plus common calendar quarters for sensitivity. Intervals are descriptive, omit model-selection uncertainty and cannot establish generalization with rare events. Do not promote on one threshold or favorable subset. Neither objective convergence nor experimental separation proves zero overfitting.
