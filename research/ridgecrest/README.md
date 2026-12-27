# Can early earthquake locations tell us where to look next?

**The strongest lead is to model how location estimates change.** At Ridgecrest,
replacing the coordinates of the same reports with later estimates helped a
simple map locate subsequent M≥3 events on six of seven days at 2 km smoothing.
The only adjustment tested here that could have been applied using the older
archive alone was much less convincing. Nearly all its benefit came from one day.

This is a screening experiment on one sequence, separate from [V5.2](../../results/v5.2/README.md).
The reference forecast, its scores and the [V5.3 detection study](../../results/v5.3/README.md)
are unchanged. The [comparison design](PROTOCOL.md) was committed after seeing
revision counts and before spatial scoring.

## What changed between releases?

We compared seven days of the [SCEDC catalog](https://scedc.caltech.edu/data/eq-catalogs.html)
near Ridgecrest, California, using each following day's published file and the
December 11, 2026 release. Between July 4 and 10, 2019 the early files listed
9,131 local earthquakes. The later file listed 13,483. Of 9,043 event IDs
matched within day and box, 1,934 (21.4%) changed horizontal position by at
least 1 km. A revision measures disagreement. A later coordinate can still
be wrong.

The M≥3 count rose from 537 to 900. Of the later 900, 492 were already M≥3
in the earlier comparison, 16 crossed the threshold and 392 had no matching
ID in the earlier day and box. Another 45 early M≥3 reports left that set.
July 6 alone changed from 288 to 609. ID changes and movement across time,
space and magnitude boundaries can all affect these counts. This comparison
cannot identify an instrumental miss rate.

See [counts by input day](counts.csv). The `common_m3` column requires M≥3
in both releases. The `added_m3` column requires absence from the older
in-box day at **all** magnitudes. The `lost_m3` column includes downward
crossings.

## Which version put more probability at later epicenters?

Build a normalized map from a single origin day D, leave the next day out,
and score M≥3 locations on D+2. The one-day gap puts the target window after
the older publication. We deliberately omit more recent activity. Each
number below is the geometric mean ratio of probabilities for the observed
0.001° cells at **2 km** smoothing. One means a tie.

| Change to the map | All 798 targets | Excluding July 6, 189 targets | Available at issue time? |
|---|---:|---:|---|
| Weight early reports using early location quality | 1.056× | 1.005× | Yes |
| Update coordinates for matching IDs only | 1.122× | 1.046× | No |
| Replace the entire early catalog with the revised one | 0.933× | 1.083× | No |

July 6 accounts for 609 of 798 targets and 97.9% of the total quality-weight
log gain. That simple rule assigns less mass to reports with lower
[SCEDC location quality](https://scedc.caltech.edu/eq-catalogs/docs/scec_dc.html).
Its weights are hypotheses. All early reports in this sample use codes A–D.
No revised quality code enters it.

The full replacement changes sign even at a different smoothing scale.
Using all days it scores 0.916× at 1 km and 1.073× at 5 km. On the
busiest target day, adding the revised-only reports to the common revised
IDs shifted probability away from subsequent targets at all three scales.
With a fixed total mass, concentrating more on yesterday's activity can
make it harder to cover a shift in activity. This result does not establish
that a richer catalog hurts a fitted triggering model.

[All spatial results](spatial.csv) give mean log ratios in nats per target,
indexed by **target** day. Take the exponential for each multiplier above.
The last four columns satisfy
`drop_old_only + coordinates + add_new_only = all_revisions` up to rounding.
Only the quality comparison is free from later information in both maps.
The common ID list itself uses hindsight. None of these ratios includes a
rate or timing forecast. Do not multiply them into the V5.2 scores.

## What to test next

1. **Economic data releases and particle detectors.** Economists preserve
   [successive releases](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/real-time-data-set-for-macroeconomists)
   and particle physicists [model measurement error](https://arxiv.org/abs/2509.00892).
   Use archived pairs of preliminary and later reports to learn a distribution
   of revisions conditional on quality, station count, magnitude and recent
   activity. Train only on pairs already available at the forecast cutoff.
   Draw plausible past locations and average the resulting forecast
   intensities. Compare independent and spatially correlated shifts against
   unchanged inputs, simple weights and uniform smoothing. Model late additions
   separately. Hold the expected count fixed for the spatial comparison.
   A later catalog is a reference release, not an absolute calibration.
2. **Weather radar.** Use [ensemble motion extrapolation](https://gmd.copernicus.org/articles/12/4185/2019/)
   on clusters of activity left unexplained by ETAS. Compare stationary,
   constant-speed and diffusing clusters along faults. Repeat the motion
   estimate across plausible catalog revisions to see whether apparent
   migration survives. California has [observed examples of fault-guided swarms](https://www.usgs.gov/publications/3d-fault-architecture-controls-dynamism-earthquake-swarm).
   Test against stationary synthetic ETAS sequences with reporting changes
   and an [ETAS ensemble](https://www.usgs.gov/publications/ensembles-etas-models-provide-optimal-operational-earthquake-forecasting-during-swarms).
3. **Gravitational waves and population ecology.** Estimate [aggregate activity
   below the detection threshold](https://arxiv.org/abs/2004.09700). Build on
   [single-station forecast work](https://seismosoc.secure-platform.com/a/gallery/rounds/47/details/14225)
   and [probabilistic network inference](https://proceedings.mlr.press/v54/moore17a.html).
   Use V5.3-style injections and unmodified controls across a larger network.
   On geographically interleaved station groups, predict the additional
   detections in a withheld group. Rotate groups and model shared noise.
   Joint misses are not identifiable from overlap alone. Time-shift stations
   as a placebo and exclude evidence already assigned to a catalog event.
4. **Fracture mechanics.** Estimate rupture direction from available waveforms
   and move some spatial mass toward the advancing end of the rupture.
   Compare with a symmetric fault axis, reversed direction and random signs.
   [California examples and a counterexample](https://doi.org/10.1029/2021JB023526)
   make this a testable hypothesis. Do not estimate direction from future
   aftershocks.

For every candidate, hold out whole sequences and locations, freeze forecast
deadlines and score against the same future release. Include quiet periods,
the expected-count penalty, calibration and uncertainty across sequences.
Compare with adaptive ETAS, V5.2 refit on available histories, and a
[completeness-robust ETAS fit](https://doi.org/10.1785/0120260082).
Report the largest sequence separately. [Work in Italy](https://doi.org/10.1029/2022JB025202)
shows why a denser catalog alone does not guarantee a gain over a strong
operational baseline.

## Reproduce

From the repository root, use Python 3.12 with NumPy 2.3.5, SciPy 1.17.0
and pytest. The script downloads [eight public files](versions.csv) into
a cache and checks their Git blob IDs. For offline replay, provide files
named `<commit>.catalog` in the cache. Use a fresh output directory.

```bash
base=$(mktemp -d)
python research/ridgecrest/replay.py --data "$base/catalogs" --output "$base/results"
diff research/ridgecrest/counts.csv "$base/results/counts.csv"
diff research/ridgecrest/spatial.csv "$base/results/spatial.csv"
python -m pytest -q research/ridgecrest
```

[Southern California Earthquake Data Center (2013), Caltech](https://doi.org/10.7909/C3WD3xH1).
The [SCEDC archive](https://github.com/SCEDC/SCEDC-catalogs) retains the original catalogs.
