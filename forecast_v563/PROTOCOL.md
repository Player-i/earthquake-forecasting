# V5.63 · Short histories at original release deadlines

Five metadata-selected monthly windows are disjoint from prior target
cells. Every sequence already appeared in V5.31. Later histories in
prior research may contain activity in four of these windows. This is
an exploratory transfer test, with no claim of independent mainshocks.
No parameter fitting or selection on this assessment. Keep all previous
ledgers and sealed regions closed.

Use the pinned V5.23 archive and the five original Reasenberg–Jones
releases listed in screen.csv. Require positive history shorter than 60
days, original full circle and depth, and both update and ComCat index
at least 300 seconds before start. Stop on a missing or changed pair,
coverage failure or incompatible clocks. Only the archived issue
catalog (including reports from origin + 3 ms through catalog end)
and its published Mcat enter the model. Include no reports in the gap.
Use the actual original start and 30 days. Lock SHA-256 of each pair
and of each sorted forecast vector rounded to ten decimal places.

Cap V5.47 background exposure at available history, min(d,60) days.
For d < 60 this is exactly V5.41 model averaging with the V5.45
30-day integral. Check by Gauss–Jacobi integration to 1e-9. Compare
against the actual issued USGS bins and matched V5.29 declining rate
(nested). Ablate by forcing persistence, thresholding inclusion (gate)
and averaging USGS with V5.29 (half). Never substitute an ablation.

Use the pinned ComCat extract at least 28 days after window end and
require agreement with complete archived counts and probabilities.
Score the maximum class in [start,end), original circle and inclusive
depth, excluding mainshock aliases. M3/M4 reporting cutoffs are
2.95/3.95. Score integrated probabilities (1-p3,p3-p4,p4), floored at
1e-6 then normalized. Primary ratio is exp(mean paired natural-log
difference) per decision. Retain M3 and M4 binary scores, Brier scores,
active and quiet totals, leave-one-group-out range and perfect ceiling.
Use V5.47 paired connected-group bootstrap (10,000 draws, seed 529)
with 95% and 98.333% intervals. Diagnostic pass requires both adjusted
joint lower bounds above one, nonnegative active totals, at least one
M4 hit and M4 ratios at least one versus both primary references.
1.30 requires that gate plus adjusted USGS lower bound at least 1.30.
Five groups cannot establish generalization regardless of point estimate.

Precommit an unchanged second test (V5.64) on all disjoint eligible
short-history starts from 23 September 2026 UTC with end by 22 November
UTC and origin in 2026, using separately hashed direct verification
and the same eligibility, score and gates. Report separately. No pooling.
