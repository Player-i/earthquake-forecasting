# V5.58 — separate small and large event amplitudes, October 2026 months

Test a physically motivated mark-specific mechanism without learning from
the new assessment. Earthquake populations can have different magnitude
mixtures. Instead of thinned identical intensities, let M3–<4 and M4+
have independently inferred productivity and recent-background rates.
For each class with fraction f=.9 or .1 (fixed GR slope b=1), split
the V5.47 Gamma prior shapes for Omori A (0.25f) and recent component B
(0.1f), retaining rates 2 and 35 respectively. Each M3+ report enters
exactly one class; bins follow original 2.95 and 3.95 thresholds.
The aftershock rate is A/(t+.05) and the optional recent component B is
present only over the last two horizons and the forecast. Prior
presence probability is 0.5, shared by both classes. Integrate exactly
over latent recent event assignments and posterior Gamma amplitudes in
each class. Since class likelihoods are independent conditional on
presence, multiply their Bayes factors, and combine the posterior
no-event probabilities of both classes for M3+ and the large class for
M4+. This preserves nesting and achieves integrated inference rather
than plug-in rates. The release-to-start gap contributes no unobserved
counts. Mean M3 prior amplitude equals V5.47; independent mark
amplitudes and their separate posterior updates are the hypothesis.

Primary candidate is the equal probability blend of unchanged V5.47
and the marked model, fixed before data retrieval. Prespecified
secondary arms are pure marked, forced-mark-local, forced-mark-decay,
unchanged V5.47, always-local unmarked, slope and split, plus the fixed
same-duration V5.29 and other V5.51 reference controls.
No parameters, weights or priors are selected on the assessment.
Tests independently sum over all assignments for synthetic histories.

Use the 43 original disjoint 30-day USGS Reasenberg–Jones release
windows from the pinned outcome-blind metadata screen (SHA256
0b3b6c504102d07751c50d372d440bdaf43df02231d6a2f40b206931161bec0f).
Forecast starts October 3–10 2026, end no later than November 9. These
are genuinely newer target windows, but all 43 mainshocks are familiar
from previous campaigns; this is not an external replication. Screen
excludes prior temporal/spatial reservations incl. V5.43 and its
aliases, the sealed SoCal cap, December 2025, earlier panels, and
original ETAS events. Use V5.51 prepare and issue. Authenticate
original versions/hash/index/cutoff/window/observations, circle and
depth; five minutes between public indexing and start for primary.
Require at least 60 days issue-time history; use all timely pre-start
issues in sensitivity. No substitute issues. Fail closed if inputs
cannot be authenticated; lock release metadata and alias union before
querying direct labels. Independent original V5.47/V5.29 quadrature
audit reused. Alias, clock, and geometry checks prevent duplicates.

Direct ComCat target retrieval uses original start/end for **30 days**,
padded original spatial circle with exact original circle and depth
recount, minmagnitude=2.95 and earthquake type, ID uniqueness,
exclude mainshock aliases, half-open target interval, exact thresholds,
default cap 20,000 and reject a full response rather than risk truncation;
require response generated at least 28 days after t1. Pin response
SHA256s before any scoring. Reuse independently implemented scalar
haversine recount, require agreement at both thresholds. All raw data
and caches stay outside Git.

Evaluate joint maximum-class log likelihood (M<3, M3–<4, M4+) per
decision, not continuous per-event density; binary and Brier scores,
activity contributions, ceiling and leave-one-group-out. Use V5.51
paired 10,000 connected mainshock-group bootstrap, seed 529, 95% and
adjusted 98.333% intervals, equal sequence sensitivity. Require
adjusted lower bounds >1 versus actual USGS, V5.29 and V5.47, nonnegative
active differences and M4 ratios >=1 versus all with at least one
M4+ hit. Record 1.3 point gain versus USGS and stronger lower bound
separately. Report failures; no model promotion or live warnings.

Reproduce: python -m forecast_v558.cohort DATA AUTUMN_RAW SCREEN_OUT
Then use V5.23 fetch and download to WORK/idx58.csv and WORK/raw.
Run python -m forecast_v558.study DATA WORK AUTUMN_RAW lock;
commit manifest before collect, commit responses.csv before write,
then verify. No raw catalogs or caches in Git.

## Retrieval-only correction before any scoring

The explicit FDSN `limit=20000` query returned HTTP 200 but omitted
`metadata.count` (validation stopped before targets were stored). Use the
same default-limit query as V5.55, which restores the count metadata;
strictly require count to match the feature array and be below 20,000.
No change to target cells, dates, outcomes, model or evaluation.
