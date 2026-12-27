# V5.67 · Does the V5.29 decline survive on unused issued weeks?

A metadata-only scan found no unused monthly cells meeting the existing
calendar and structural rules. Freeze a different horizon explicitly.
The V5.63–64 evidence selected V5.29, but did not establish a 1.30
gain. No fitting or threshold selection on either new assessment.
Use identical models, cutoffs and tests for V5.67 and V5.68. Report
separately. Familiar sequences and exposure to later histories in
previous research preclude a claim of unseen mainshocks.

Use the pinned V5.23 archive and cohort.py. Earliest disjoint original
seven-day release per eligible sequence, excluding all reserved cells,
December 2025 and the protected 2026 Southern California region.
Require positive catalog exposure, actual published Reasenberg–Jones
bins and both original product hashes. Keep the entire 66-row screen
reserved. Reject any index less than 300 s before start without
substitution (one late index). No gap updates, revised events
or current catalog values enter predictions. Freeze the 65 eligible
input pairs and prediction hashes before verification.

V5.29 is the unchanged nested declining model in forecast_v545.horizon,
with its seven-day exposure and V5.29 M4 fraction. The mixture is the
V5.41 full-history alternative with the same exposure. Check integrated
probabilities by independent quadrature. Primary references are issued
USGS, mixture and a reporting proxy. For the proxy, interpolate the
log of −log(1−p) between neighboring integer USGS magnitude thresholds
at max(threshold, issued Mcat), clipping only interior interpolation
inputs to [1e-12,1−1e-12]. Average that hard threshold forecast with
unmodified USGS in equal shares. This is a fixed sensitivity control,
not a measured detection function. Retain hard-only, forced persistence,
gated persistence and a 50/50 USGS and V5.29 average as ablations.

Use the complete archived counts checked against a separate recount of
the pinned ComCat extract at least 28 days after end. Verify original
circle, inclusive depth limits, half-open week and mainshock exclusions.
Reporting bins use 2.95 and 3.95. Take normalized class probabilities
(1−p3,p3−p4,p4) floored at 1e-6. Primary score is exp(mean paired
natural log difference) per week. Report Brier, active and quiet totals,
perfect ceiling, deletion range, binary M3 and M4 and descriptive binary
subsets where Mcat is no higher than the corresponding raw cutoff.
Use 10,000 paired whole connected-group resamples, seed 529, 95% and
98.333% intervals. Require all three adjusted joint lower bounds above
one, nonnegative active totals, at least one M4 hit and no M4 point loss
versus any primary reference. To meet 1.30 also require adjusted USGS
lower bound at least 1.30. No post-score replacements or pooling.
