# What could better measurements buy at Ridgecrest?

Exploratory spatial diagnostic inspired by [real-time economic data](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/real-time-data-set-for-macroeconomists).
We selected this sequence, box and dates after looking at catalog revisions.
We saw the daily counts and the July 5 location changes before specifying
these comparisons. No prospective or independent benchmark claim is possible.

## Data

Use the [SCEDC daily archive](https://github.com/SCEDC/SCEDC-catalogs),
file `SCEC_DC/2019.catalog`, with the [eight pinned versions](versions.csv).
For each UTC origin date D from July 4 through July 10, 2019, compare its
local earthquake reports (`eq l`) in the **following day's** snapshot
(committed around 23 UTC on D+1) with the same day in the December 11, 2026
release. Ignore any later origin days in the historical file. An archive
can lag the live feed. These are two releases of the record. Neither gives
the timing of individual detections or ground truth.

Keep 35.4 ≤ latitude < 36.2 and −118.1 ≤ longitude < −117.1 in each version.
Match IDs within day and box. Report all, M≥2 and M≥3 counts, overlap, and
great-circle horizontal revisions using a 6,371 km radius. Tabulate how often
a newly qualifying M≥3 report already had the same ID below threshold.

## Spatial screen

Build maps from day D alone using all magnitudes. Leave D+1 unused.
Evaluate the same M≥3 locations in the revised catalog on D+2, the first
full UTC day after publication. No updates during scoring. Use five maps.

1. All early reports, equal weights.
2. All early reports, weights 1, 0.75, 0.5, 0.25 for early location codes
   A through D. This deliberately simple reliability hypothesis uses only the
   older snapshot. These weights are arbitrary, not estimated probabilities.
3. Common IDs, early coordinates, equal weights.
4. Common IDs, revised coordinates, equal weights.
5. All revised reports, equal weights.

Compare 2 vs 1 for an implementable change, 4 vs 3 for coordinate changes,
and 5 vs 1 for all revisions. Maps 3–5 use hindsight, even the intersection
of IDs. Separate the two membership steps (3 vs 1 and 5 vs 4). This ordered
decomposition is descriptive and can depend on the path.

For each report spread its mass with a circular Gaussian on local Cartesian
coordinates at 35.8° N, conditional on falling in the box. Use a 2 km standard
deviation and also report 1 and 5 km. Mix in 5% uniform probability. Integrate
over each 0.001° reporting cell centered on the catalog grid, including the
outer half cells around the extreme included centers. Compare by mean paired
natural log probability difference, weighting each target equally. Also show
each day separately and the pool without the busiest target day.

This tests a fixed map **conditional on occurrence in the box**. The model
has no rate, magnitude or timing prediction. Do not compare its ratios with
the full V5.2 space–time likelihood, infer causal effects or revise benchmark
claims. A future test would need independent sequences, actual publication
cutoffs, a strong reference and full likelihood including quiet periods.
