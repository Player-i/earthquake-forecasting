# Matched SCEDC magnitude experiment

## Data and cutoffs

Use the SCEDC EarthquakeNPP calendar, with 1981–84 auxiliary history,
1985–2004 training, 2005–13 validation and 2014–19 test. As separate
retrospective checks, continue the 2014 fits through 2020–25 and Jan–Nov
2026 without updating their parameters. These windows have been studied
in earlier project work. No period establishes prospective skill.

Run the five requested (target, history) pairs (3,3), (3,2.5), (3,2),
(4,3), (4,2). The M4 target is an extension using the same calendar.
Use reported magnitudes at or above the threshold after EarthquakeNPP
rounding. Both models see exactly the same history, including previous
small events, immediately after origin and excluding ties. Reverse the
upstream coordinate jitter before filtering and use 0.001 degree cells
clipped to the SCEDC rectangle. Use identical precision and no other
catalogs or availability information. Do not expose the current mark.

## Fixed comparison

Fit the ETH model with etasfast separately at each history threshold.
Estimate the conditional probability of meeting the target from the
fitting window's frequency above that threshold. Multiply both ETAS
intensity and integral by this fraction. Fit a separate V3 boosted-tree
intensity correction per pair to target events and sampled controls under
the same ETAS measure. Use the repository's medium V3 tree (400 steps,
15 leaves, minimum 200 rows, learning rate 0.05, L2 1), catalog, base and
location features. Start at 90% corrected intensity and 10% ETAS.
This is a fixed, retrainable V3 recipe, not the private V5.27 ensemble.

Score the initial comparison before the search. Keep assessment outputs
separate and do not read the scores until selection is frozen. Report
the unmodified initial result and every loss. ETAS fits and controls stay
fixed within each split. Refit both the ETAS parameters and correction
on train plus validation for assessment. No hyperparameters or thresholds
are to be chosen from any assessment window.

## Thirty validation rounds

Optimize the equal-weight mean gain in joint nats per target over the five
validation panels. Start with the fixed model. In each round try a new
intensity as a convex addition to the incumbent and keep it only for an
improvement of at least 0.0001 nats per target. Use one common blend
weight across panels, including zero as the option to keep the incumbent.
Explore tree capacity, feature subsets including neighborhood geometry
and recent activity, regularization, shrinkage and count scaling. Store all
30 proposals, weights and decisions. Rebuild only the selected combination
for final scoring. Any improvement on validation is subject to selection.

## Scores

Use regional point-process likelihood with log cell rates at target
events and integrated target intensity throughout each window, including
quiet periods. Use independent repeated integration samples on assessment.
Split gains into time and conditional location with spatial sampling at
target times. The joint score is primary. Report paired 95% block intervals
for likelihood ratios using two and six consecutive 30-day blocks.
Compare identical targets across cutoffs as well as models within each
cutoff. The model comparison is Stockman-style, not an exact reproduction
of the original paper or the published EarthquakeNPP point scores.
