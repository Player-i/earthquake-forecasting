# V5.36 · Does the timing of aftershocks improve the weekly forecast?

The challenge is 2.37× geometric probability per weekly decision against
issued USGS. Always show the perfect forecast ceiling exp(−mean log USGS).
The historical continuous ratio per earthquake is a different estimand.

## Lock

Use the pinned V5.23 archive. Primary sample is all qualifying day-ten
releases from cohort.py, 138 candidates before final index, product and
coverage checks. SHA-256 of the screen ordered CSV is
627abf226f40c66c0cce24dba1cc3fac7bbfca344e86c1e64655c2dfdf658e60.
One version per mainshock. These are new target weeks for familiar
sequences. Exclude weeks intersecting earlier V5.23 or V5.31 target
circles in both time and space, December 2025, and windows extending
into October 2026. No sealed sample. Require ComCat index strictly
before start, both file hashes, exact V5.31 product checks, intact
V5.23 coverage and maturity checks. Record exclusions without substitutes.
Commit the final release list before scoring. Recount and require agreement
with the pinned labels. Keep the original circle, depth bounds, 7 days,
M3 and M4 reporting thresholds (raw magnitudes at least 2.95 and 3.95).
No forecasts issued live. Public product access by window start is assumed.

## Standalone model

Learn the temporal decay from each individual as-issued catalog. Use
the attached aftershocks starting 3 ms after the issued mainshock, through
catalog cutoff d in days. No later observations or USGS probabilities.
There are no learned cross-sequence parameters, calibration scores or
updates from assessment labels. The only calibration sample is each
sequence's pre-cutoff history, separated from the target week by the gap
up to forecast start s.

For p = 0.55, 1, 1.45 with prior masses 0.2, 0.6, 0.2 use rate
A f_p(t), where f is (t+0.05)^(-p) scaled to integrate to log(21)
over the first day. A has Gamma(shape 0.25, rate 2) prior.
With H and F the integrated kernels over [0,d] and [s,s+7], respectively,
weight each p by its prior times the product of f at the n issued M3+
times divided by (2+H)^(n+0.25). Multiply by the square root of the
conditional time likelihood of all available M2.5 to below M3 reports
(product of f/H, raw [2.45,2.95)). This discounted auxiliary likelihood
can be biased by short-term incompleteness. It changes the shape weights
only. For each p integrate out A analytically. Predict 1−(1+qF/(2+H))^
(−n−0.25), averaged over the updated weights, with q=1 for M3 and
unchanged V5.29 thinning for M4. No forecast updates during the week.

## Analysis

Use V5.30 three-category maximum score and floors. Paired 95% percentile
intervals with 10,000 connected-group resamples, seed 529. Require lower
bounds above one against both issued USGS and standalone V5.29, plus M4
point gain at least one against both for advancement. For the 2.37× claim
require lower bound at least 2.37 against USGS. Include Brier, M3/M4 scores,
leave-one-group-out sensitivity and separate active and quiet contributions.
Controls include fixed p=1 (exact V5.29), omitting auxiliary earthquakes,
prior weights without timing updates, and the earlier half-USGS blend.
Show 2026 and earlier day-ten periods separately as diagnostics as well
as the previously examined V5.23 periods and V5.35 California selections.
Never pool old and new decisions or treat these intervals as independent.
