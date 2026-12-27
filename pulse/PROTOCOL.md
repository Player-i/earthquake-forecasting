# First 48 hours and weekly escalation

## Fixed question and cohort

Do first-48-hour measurements improve the probability and ordering of first M4+ and M5+ crossings relative to the upgraded ETAS in limits.controls? Use only the original catalogs and measurements through observation time. All methods see the same reports. Keep every qualifying seven-day window, including non-crossings. The 722 cases already scored in limits and all other assessment scores and labels are excluded from search. This is historical research. The catalogs have revisions and unequal completeness, and all eight later regions share the EMSC archive.

Use the unchanged escalation.panel.sequences and escalation.features.eligibility rules. Require a seed and at least one aftershock with magnitude ≥2.95 in the first 48 hours and inside the seed radius max(10,10^(-2.44 + 0.59 × magnitude)) km. Depth lies between −5 and 700 km. Keep disks within the study box and enforce non-overlap while windows are active. Exclude the Southern California buffer inherited from escalation. First crossings require a seed and all in-disk observations strictly below k−0.05. Forecast from the next strictly later whole UTC hour after the cutoff for seven days. Gap reports are in neither window. M6 is an exploratory output only.

## Development and hillclimb

Use 13,801 pre-2017 development examples from the ten original regions. Keep the calibrated ETAS benchmark as implemented with all 35 reporting and decay measures. Use a separate agent without data or feedback for each of twelve fixed hypotheses. Derive each family from M≥2.95 observations in the seed disk and an optional annulus out to four radii during the first 48 hours only. Historical input to the shared benchmark remains unchanged. Compare exactly the same model before and after adding feature columns, using identical regularization and training-only standardization. Each extension fits all nested thresholds as in the benchmark. The extra descriptors receive the inverse hyperbolic sine transform before standardization.

Run chronological validation in 2012–16 with a 28-day gap between the end of included training targets and each fold boundary. In a second stream, omit the same parity of development networks during calibration. This perturbation applies to the calibration layer only. The underlying temporal ETAS still uses local past reports. Preserve the earlier model choices. Use 2012–15 measurements with mature targets at least 28 days before 2016 for weight selection. The 2016 year remains a diagnostic. Pre-2017 data have been used in earlier studies and cannot provide a new test.

Begin with the upgraded ETAS. Add one feature-family model per round in numeric order. Add one model containing all twelve families in the final round. Reoptimize all available nonnegative weights summing to one after each addition. Use the same weight across thresholds. Apply vertex bounds [0.000001, 0.999999]. Use the limits.search objective with the following penalty substitution. Weight normalized log loss 95% and paired logistic ranking 5%, averaging M4 and M5 and both streams equally. Log loss weights mix per-case and square-root region size equally. Compare each crossing with up to 64 negatives from its region, using fixed seed 830159 and probability differences divided by 0.10 or 0.025. Penalize the squared displacement of benchmark weight from one by 0.0001 and the sum of squared remaining weights by 0.0005. For gradient g and simplex weights w require the numerical convex bound g·w − min(g) ≤ 1e−8. It bounds improvement by reweighting only. Select the highest-weight individual family, breaking ties by round order, as the sole standalone hypothesis to carry forward. No later data can change these decisions.

## Geographic and temporal transfer

Fit local temporal ETAS on each site's pre-2017 cases, imposing the same 28-day gap. Select three analogs from the ten older regions using the same 2015–16 past magnitude, rounding and depth summaries as limits. Use all qualifying cases in 2017–22 UTC, with complete target windows. The rectangles in data.BOXES were selected for location and pre-2017 coverage. They are disjoint from the earlier regional rectangles. Keep optional annulus truncation at catalog edges. No claims of being geologically independent.

|Area|Latitude|Longitude|
|---|---|---|
|Caribbean|10 to 23|−80 to −57|
|Caucasus|35 to 46|45.1 to 58|
|Iran|22 to 34.9|45 to 65|
|Pamir|27 to 45|65.1 to 74.9|
|Red Sea|0 to 21.9|30 to 45|
|Levant|26 to 34.9|29.1 to 44|
|Alaska|47 to 72|−179.98 to −141.01|
|Central US|33.1 to 47|−108 to −83|

Freeze the selected model, then all forecasts and their issue inputs. Reproduce forecasts before generating outcome files. Earlier reports during replay may enter later observations. Report all regions. Show a secondary sensitivity removing cases overlapping earlier worldwide study disks during active windows. The overlap can depend on future activations and cannot act as an eligibility rule. Do not use any outcomes for further tuning.

## Scoring and decision

Primary metric is paired binary log loss in nats versus upgraded ETAS on pooled first crossings. Positive percentage reduction favors the candidate. Key discrimination metric is the probability a hit outranks a non-hit in the same region, weighting by number of comparable pairs, with half credit for ties. For both blend and leading family versus benchmark, report both thresholds, 95% intervals and conservative 99.375% intervals for these eight contrasts using 20,000 paired region-quarter bootstrap draws. For ranking, resample quarters separately within regions and discard draws with no pairs. A signal needs a positive adjusted lower bound on discrimination and no degradation of mean log loss at that threshold to count as supported here. A claim of lower loss requires the adjusted lower bound for loss reduction to be positive. Interpret rare-event results cautiously regardless. Bootstrap intervals omit fitting uncertainty and cannot establish no overfitting.

Also report calendar-quarter uncertainty, equal-area scores, other model controls, expected versus observed counts, separation by one vs several early aftershocks, and top 1%, 5% and 10% workloads within each area. Joint all-feature ETAS and uncalibrated local temporal ETAS are diagnostic only. No operational warning or issued-USGS comparison is part of this protocol.
