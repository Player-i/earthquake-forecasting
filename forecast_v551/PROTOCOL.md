# V5.51: causal trend in recent aftershock intensity

Test the fixed two-horizon V5.47 model with a recent background component
whose rate can rise, fall, or remain constant. Use prior mass 1/2 on no
background and 1/6 on each of the three local shapes. Use exponential
slopes +/- log(2) per horizon with equal integrated historical exposure.
Hold the rate constant beyond one horizon after cutoff. Keep priors and
M4 thinning unchanged. Integrate the joint occurrence probabilities over
the original window, including no events. No fitted parameters or
assessment-driven choices. V5.47 and V5.29 duration-matched controls,
forced local, forced trend, rising and falling arms and half blend are
prespecified. Numerical enumeration tests independently check the mixture.

## Cohort

Select earliest disjoint 1-day issue with at least 2 full days of released
history, nominal age 2–28 days inclusive, one per mainshock alias and no
overlap with earlier reserved forecast cells. Restrict the archive to
Dec 2024–Sep 22 2026 inclusive, embargo December 2025 histories and
targets, conservatively exclude sealed Southern California regions for
2026, ETAS sequences, and Ridgecrest. The resulting 135 issues are in
screen.csv (SHA256 3c5928001b94f30662db59ff6d20509aba6ef7746f609637c738c1f9c8967664).
No outcomes or issued probabilities entered the selection. Prior work
studied other windows on familiar mainshocks. Model/period comparisons
cannot be treated as independent external replication.

Use official product indexing >=300 seconds before the forecast start
for primary analysis, and all pre-start products as sensitivity.
Require original technical catalog and all original file hashes,
published M3/M4 totals, original spatial and temporal cell and complete
verification archive with a 28-day maturity margin. Exclude late or
short lead issues without replacement from primary. Fail closed on
missing metadata or hashes, ambiguous units/cell, incomplete/recount
mismatch or numerical failure. Freeze verified manifest before scoring.

## Metric and decision

Use 1-day maximum magnitude class (below M3, M3 to below M4, M4+),
using reported thresholds 2.95 and 3.95 as in published observation
count conventions. Joint geometric mean probability ratio against
USGS, V5.29 and V5.47, separate binary scores, Brier, active/quiet
contributions and leave-one-cluster-out. Paired 10,000-group bootstrap
seed 529, 95% and 98.3333% intervals. Require adjusted lower bounds
above 1 for all three comparisons, active gains nonnegative, binary
M4 gain >=1 and at least one M4 hit. Record whether USGS point gain
>=1.3; strengthened goal requires adjusted lower bound >=1.3 and
all criteria. Weekly and monthly comparisons remain distinct.
Do not promote or reinterpret the metric to claim success.
