# V5.38 · Does a persistent component help during active weeks?

V5.36 did not distinguish timing adaptation from V5.29 and lost to USGS
on active weeks. Keep V5.29 as the internal comparator. Test a new
standalone forecast at day 19 without fitting to assessment outcomes.

## Sample and clocks

Use the [screen](cohort.py) and its 135 candidates, SHA-256 of ordered CSV
1336a9d9ff389f5249bc42214977419d7a5cb1568cc4b4434540e77c98eda1dc.
Same V5.36 release verification, strict update and index before start,
geometry, depth, thresholds, label vintage and coverage. Only this time,
nominal age must be 19 days. Disallow intersections with earlier V5.23,
V5.31 and V5.36 target windows in both space and time. No new sequences
are claimed. The previous weeks can enter only as part of the attached
as-issued history. Do not read prior outcome labels into the model. No
sealed weeks. Commit hashes and exclusions before scoring. No replacements.

## Hypothesis

Through the product cutoff d, treat M3+ reported activity as a sum of a
declining rate A/(t+0.05) and constant B, in days after the mainshock.
Use independent Gamma priors with shape and rate (0.25, 2) for A and
(0.1, 35) for B. This weak additional prior averages 0.02 events a week
before history. The constant term is statistical, without a claim of
physical attribution. Integrate both rates and all possible assignments
of the historical events analytically. Forecast for the original seven
days beginning at s, without adding exposure or observed events in the
gap. Thin for M4 using unchanged V5.29. All hyperparameters fixed.
The only updating sample is pre-cutoff history. The model and both
controls omit USGS forecast probabilities.

## Test

Primary is maximum magnitude class per week across all accepted
releases versus issued USGS and V5.29, V5.30 floors and normalizations.
Check against V5.36 adaptive decay, the half-USGS blend, and the
ablation forcing all historical observations to the declining component
while retaining the extra prior after zero persistent observations.
Use paired 95% intervals from 10,000 connected-group resamples with
seed 529. Include leave-one-out, Brier, active and quiet nats, M3 and
M4 hit scores, ceiling, and earlier/2026 diagnostics separately.
Require both primary lower bounds above 1, nonnegative active-week log
difference and M4 point gain at least 1 against both for advancement.
The 2.37× claim requires lower bound at least 2.37 versus USGS. No
metric switching, pooling with prior panels or deployment.
