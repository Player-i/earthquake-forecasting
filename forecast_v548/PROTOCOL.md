# V5.48 · Transfer the forced recent background to other mainshocks

Freeze the exact V5.47 always_local forecast as the primary candidate.
Retain its full model average (mixture), V5.29 (nested), issued USGS,
half blend and all other ablations. The V5.47 outcomes motivated this
choice. Do not refit any parameter or use any V5.48 labels for selection.

## Population and release checks

Use the first nonintersecting 30 or 31 day product at each opportunity in
update-time order on V5.31 mainshocks outside V5.23. Require two full
horizons of post-origin exposure. Exclude earlier calendar reservations,
all earlier intersecting forecast cells and December 2025, including
later input histories that cross that month. No outcomes after September
2026. The screen contains 67 original windows from 17 mainshocks. Its
SHA-256 is 723cc9a27bd8b1ded55e38d3505017f703d34b0d8c6e7f01cff25bf948ec0e31.
Commit the metadata and paired hashes before verification. Use V5.47's
clock, pre-start indexing, region, catalog, observation, release and
maturity checks. No replacements for late indices. Block on unresolved
source or numerical mismatches. Check the V5.47 model and both arms
against independent quadrature at absolute tolerance 1e-9 before scoring.

## Endpoint and decision

Use the V5.47 integrated predictive probability of each issued window's
maximum class, M3 and M4 binary scores, identical reporting bins and
paired whole-group bootstrap (10,000 draws, seed 529). Score each decision
once, with equal-mainshock and leave-one-group-out sensitivity. Separately
repeat the analysis for leads of at least 300 seconds from public indexing
to window start, provided at least two mainshocks remain.

Success requires lower endpoints of paired 98.3333% intervals above one,
nonnegative active-window log gains and M4 point gains at least one
against **all three** of USGS, V5.29 and V5.47, with at least one M4 hit.
The two-reference diagnostic is secondary. Report 95% intervals too.
The 2.37 goal requires the adjusted lower bound versus USGS to reach
2.37. No promotion. These mainshocks have previously had weekly forecasts
assessed. The new assessment uses different windows and mainshocks from
the V5.47 selection sample. Indexing time is a proxy for availability.
