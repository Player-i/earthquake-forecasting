# V5.43 · Can a gated background improve 48-hour forecasts on new mainshocks?

V5.41 reduced error against V5.29 at day 56 but its M4 gain against
USGS fell below one. V5.42 could not test the M4 hit trade-off. Return
to the original M4 fraction and allow a persistent rate only where the
history favors it. With V5.41 posterior inclusion p, take the positive
part of 2p−1 as the weight on V5.38 and the remainder on V5.29.
This is a fixed decision rule. V5.41 is the ungated ablation and
V5.29 and V5.38 are its endpoints. No fitting on the verification weeks.
Use the same weight at both thresholds. Only the published history
through cutoff enters the model.

## Fixed sample

Freeze the 12 screened releases in [manifest.csv](../results/v5.43/manifest.csv),
SHA-256 53fc07dc11b1ac5b103a38b15a760795694e007e235af8c4322e0c44d3fab327.
From the V5.42 metadata snapshot, take the first US update within
47–49 hours of the preferred origin then require exact 48-hour nominal
age relative to the issued origin. No substitutions. Target starts from
Nov 12 through Dec 10, 2026 UTC. Require complete original product pairs,
technical catalog and issuance clocks, index strictly before the week
and no prior evaluated mainshock alias or overlapping earlier target.
The V5.39–41 releases are subsets of the V5.23 mainshocks and all those
weeks ended by October. The last new window ends December 13 at 04 UTC,
before V5.25 starts. Keep all other protected panels sealed.

Use all nine eligible weeks together. Do not retrieve any verification
labels before every selected week is at least 28 days past its end
(January 10, 2027 at 04:00 UTC). Use V5.24 padded USGS requests and
V5.42 counting rules. Freeze response hashes in Git before scoring.
Reject incomplete targets. Retain exact circle, depth, [start,end),
mainshock ID exclusions and raw 2.95/3.95 boundaries.

## Evaluation

V5.30 normalized three-category log probability and Brier, recorded
M3 and M4 binary scores, quiet and active contributions, deletion
sensitivity, attainable ceiling, 10,000 paired overlap-group resamples,
seed 529. Compare against USGS and V5.29 primarily, then the ablations,
V5.36 and the half-USGS blend. Require both primary 95% lower bounds
above one, nonnegative active contributions and no M4 point loss versus
either, with at least one M4 hit for a promising result. Require USGS
lower bound at least 2.37 for the requested margin. Given the small
sample a successful result still needs another independent replication.
No forecasts issued, automated runs or interim outcome checks.
