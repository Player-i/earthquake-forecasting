# V5.42 · Does integrating the M4 fraction help on autumn forecasts?

V5.41 missed the M4 criterion. Keep its M3 forecast exactly. Average
its M4 probability over a Beta distribution with parameters n4+0.1+g
and n−n4+1.9−g, with g=10^(clip(Mc,3,4)−4). Its mean is the unchanged
V5.29 thinning fraction. Use 32-node Gauss–Jacobi quadrature on the
analytic mixture survival. This can only lower M4 probability by
concavity, a possible cost on hit weeks. The plug-in calculation V5.41
is the ablation. No refitting or post-issue observations.

## Frozen autumn transfer

Use the V5.24 discovery list (21 mainshocks, September 23 to November
12, 2026) and earliest USGS update within an hour of age ten days.
Require nominal ten-day age, exact product pair and checksums,
technical cutoff through public indexing strictly before target start,
the original circular region, depths and seven-day horizon. Target starts
October 1 to November 12 UTC inclusive. No substitutions. Exclude earlier
aliases outside this autumn study and intersecting previously evaluated
forecast windows in both space and time. Ten eligible issues in the
[screen](../results/v5.42/manifest.csv), SHA-256
1c1c0737ef4a8b9a3c646976ea83bed281a5c13ce64c37260866e84a796468f8.
These are new weeks on familiar sequences. This study stays separate
from the three later-lag panels. Commit this protocol and product list
before requesting outcomes. Commit response hashes before scoring.

Use the V5.24 direct USGS query and require at least 28 days of maturity
after week end. Recount earthquakes within the original circle and depth
bounds over [start,end), excluding mainshock aliases and using raw
M2.95 and M3.95 thresholds. Keep quiet weeks. Reject missing responses.

## Diagnostic only

Score V5.30 normalized three-category weekly log probabilities, binary M3
and M4 log probabilities and Brier. Use the V5.39 paired groups and 95%
percentile intervals with 10,000 resamples, seed 529. Show score ceilings
and active-week contributions. Primary diagnostic is M4 versus V5.41 and
USGS. Also compare matched weekly forecasts from V5.29, V5.36, V5.38,
V5.39, V5.40 and the half-USGS blend. A tiny sample cannot authorize a
promotion. Require at least one M4 hit before interpreting hit performance.
No pooling or model selection. The direct catalog is revision-prone.
