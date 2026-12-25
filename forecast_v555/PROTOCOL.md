# V5.55: within-sequence prequential model weighting

Use V5.29 (prior weight .25), V5.38 (.25), V5.47 (.5). Score up to
eight completed nonoverlapping 7-day windows ending at released catalog
cutoff, each with at least two full previous horizons. Use only reported
history before each internal start, and the maximum class in [start,end).
Discount older scores by 2^(-age/4 horizons), temper accumulated log
scores by .5, then shrink the resulting weights halfway to the prior.
Fall back to prior weights with fewer than two internal windows.
Predict the real issue window from the actual released technical
catalog and weighted integrated probabilities. M4 labels are nested
within M3. Internal historical reports and Mcat are reconstructed from
the actual issue's catalog and may include revisions since those
internal starts. All are available as of the actual forecast issue.
No external fit, no target data. Compare fixed mixture, unshrunk and
undiscounted variants, plus unchanged V5.47, V5.29, V5.38 and USGS.

## Assessment

New target weeks in October–November 2026, separate from the pinned
earlier archive calendar. All 15 original eligible windows from seven
autumn mainshocks selected by cohort.py, SHA256
d6ca6ca2aa40a05c8810e980972d4e510c81f37634234bf9c278f76b25eb2054.
Exclude all V5.43 aliases, the sealed SCEDC cap and all earlier reserved
target windows. Original circles, depths, clocks, M3/M4 bins and issue
hashes verified. Require at least two full post-origin history horizons
and >=300 seconds before target start for public indexing. Earliest
start October 12, 2026 14:00 UTC and last end November 11 14:00 UTC.
No late substitution. Reserve 15 as primary. Also report 11 decisions
on six mainshocks outside the earlier archive (excluding us6000tx38);
some of these sequences were previously studied in V5.24/42.

Lock the complete protocol and issue source hashes before requesting
labels. Retrieve original target cells from public ComCat with padded
spatial query; require >=28 days of maturity from each target end,
complete query, original depth and geometry, [start,end), consistent
M2.95/M3.95 thresholds and mainshock exclusion. Never request reserved
target data. Pin response hashes in Git before scoring. Independent
scalar recount verifies both thresholds. Preserve raw responses outside
Git. No deployment, live alerts, or promotion.

Use V5.51 joint and binary scores, paired sequence/overlap bootstrap
with 10,000 draws seed 529, 95% and adjusted 98.3333% intervals, Brier,
active/quiet and deletion sensitivity. Require adjusted lower bounds
above one and active/M4 gains nonnegative against issued USGS,
V5.29 and V5.47 with at least one M4 hit. Report point 1.3× versus
USGS and stronger adjusted lower bound, no metric switching.
