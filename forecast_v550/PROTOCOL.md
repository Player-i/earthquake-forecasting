# V5.50 · Ridgecrest transfer with historical release deadlines

Test the fixed V5.47 mixture against issued USGS and the declining
V5.29 control on an older sequence outside the recent issue panels.
Test V5.48 always_local, the V5.38 full-history persistent component
and the half blend as secondary controls. No outcome calibration.
This is a single-sequence stress test, with earlier calendar dates
than those that motivated the model. It cannot establish generalization.

## Availability comes first

Use the pinned V5.23 metadata on ci38457511. Require both published
M3 and M4 bins in the same original 30-day window, two full horizons of
post-origin exposure, intact circular geometry, a technical catalog,
integer issue age, and original update before window start. Keep
earliest nonoverlapping windows through December 1, 2024 UTC in start,
update and identifier order. Screen digest
8647a34a1c7a313f80b9fd38d9fb527857edd1200484ea0d6bcc2e9e6a26c75a.
Do not approximate missing probabilities from other bins.

Require historical index times and official hashes for every screened
issue. Exclude late releases and those indexed less than 300 seconds
before start, without replacement. Require both original files for each
eligible issue and V5.47 validation. If an official payload is inline,
first document and test a lossless verified decoder in a new commit.
Stop for unverified metadata or fewer than six eligible forecast
decisions (each with a monthly target). Commit the verified manifest
and scorer before reading target labels or scoring.

## Fixed analysis once unblocked

Use the issue catalog only, with no use of the observation gap, V5.45
monthly recount and V5.47 integrated probabilities. Require the original
circle, depth, [start,end), 2.95/3.95 bins, maturity and archived count
agreement. Contrast observed maximum-category log probability per window,
Brier score, threshold log scores and active versus quiet contributions.
A favorable diagnostic requires point gains above one at both primary
comparisons, nonnegative active gains and M4 ratios at least one with
an M4 hit. Report leave-one-window-out ranges and paired moving-block
95% intervals conditional on this single sequence. Draw contiguous
three-decision blocks with replacement from the chronological series,
uniform on all valid starts, concatenate and truncate to sample size,
10,000 replicates with NumPy default_rng(550). No inference across
mainshocks. No model promotion.
