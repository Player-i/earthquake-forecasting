# V5.66 · Does the simpler declining rate transfer to new mainshocks?

V5.29 beat the V5.63 mixture in both short-history tests. Fix that
duration-adjusted declining rate as the primary model, retaining the
mixture as the second reference after issued USGS Reasenberg–Jones.
No fitting, calibration or model selection on these three sequences.
The five and nine earlier decisions are development evidence only.
The issue age now changes to 48 hours, so the comparison also tests
transfer to a substantially earlier stage of the sequence.

## Frozen sample and clock

Use the discovery and release rules in cohort.py with the listed six
screen rows and three eligible IDs in results/v5.66. Require the first
US UPDATE within 47–49 hours of origin, exact two-day creation lag,
matching origin and cutoff, authenticated original product pair, and
public index by 2026-12-20 00 UTC at least 300 s before original start.
No replacements. Use only that original history. Exclude reserved aliases,
overlapping target cells and the protected Southern California cap.
The permitted start interval is [2026-12-13 04 UTC, 2026-12-18 00 UTC).
This replay was locked after issuance, with no target queries. It is
not a live prospective forecast.

Use the V5.63 integrated probabilities with no gap reports, the original
circle, depth and 30-day interval. Keep V5.63 vector names for hash
compatibility. In evaluation rename nested to candidate and the old
candidate to mixture. Independent integration must reproduce all hashes.
Additional ablations are the always-persistent model, gated inclusion
and the 50/50 USGS and declining-rate average.

## Protected verification

The last 30-day window ends on January 14, 2027 at 02 UTC. All three
pass 28 days of maturation on February 11 at 02 UTC. Their dates
intersect the V5.25 reservation period. Honor its May 6, 2027 00 UTC
seal. Before any label query, authenticate and pin the full V5.25
reservation inventory including all original week bounds, aliases
and circle geometries, and check any intervening reservations.
Run checkpoint.preflight against that inventory. Missing coverage,
shared aliases or intersecting protected cells block the whole panel.
No interim scoring or automatic collection.

After clearance use V5.64 direct target validation and canonical
hashing. Commit the response digests before scoring. Independently
recount the exact half-open months with inclusive depth and radius,
exclude mainshock aliases, and require M3 and M4 cutoffs 2.95 and 3.95.
Abort on drift or disagreement. Use checkpoint.future_table for
the V5.47 integrated three-class likelihood, binary and Brier scores,
active and quiet contributions, ceiling and deletion range. The gain
is exp(mean paired log difference) per original month. Keep the V5.63
10,000 paired group draws (seed 529), adjusted endpoints and gate,
calling forecast_v539.replay.decision with references usgs and mixture.
Both adjusted joint lower bounds must exceed one with nonnegative
active contributions, no M4 ratio below one, and at least one M4 hit.
The 1.30 objective additionally requires adjusted USGS lower bound
at least 1.30. Three mainshocks provide a diagnostic only. Never
pool with the earlier panels or infer operational superiority.
