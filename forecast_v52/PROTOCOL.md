# V5.2 retrospective protocol

Recorded before scoring these candidates. All seven California test windows have been
used in earlier research. This is an exploratory comparison. Keep the V3 reference and
the V5.1 results intact. Do not claim a prospective result, a physical limit or a
state-of-the-art ranking from these runs.

## Observation model

* Verify the same 33 source files as V5.1. Invert the upstream seeded offsets on
  duplicated coordinates in file order. Verify the duplicate mask and replay the
  offsets. Round catalog times to milliseconds to remove artificial sub-microsecond
  ordering. Apply region and magnitude filters to recovered reports before binning.
* Fit regional and adaptive ETAS again from the recovered reports using the original
  training boundaries and frozen adaptive settings. History includes only strictly
  earlier reports at their recovered coordinates. Use the original immediate-update
  assumption. No fitted parameter may use test outcomes.
* Score the cell of a report, at 0.001 degrees on SCEDC and ComCat, 0.0001 on
  WHITE and both QTM tasks. These are chosen comparison resolutions. They do not
  estimate individual location errors. Use the nearest grid center with half steps
  going toward positive infinity for both events and ETAS controls. Within a cell,
  learned multipliers are constant at a given time. The underlying base varies.
* Integrate both ETAS event rates over each cell intersected with the task polygon,
  with spherical area weights. Use Gauss quadrature, starting at order 2 for the
  triggered term and 6 for the background. Compare against higher orders on 128
  evenly spaced test events per task. Increase the relevant orders if the maximum
  absolute log difference exceeds 0.001 nats. Never discard a boundary report.
* Use the original regional compensators and the shared ETAS control variate for
  the learned corrections. Draw 3 controls per expected training event (seed 103)
  and 5 per expected test event (seed 104). Preserve the V3 tree choices, blends,
  and training-only normalization. Report any numerical limitations.

## Comparisons

Train four arms separately with the same sampling and evaluate a fixed pool.

1. **v3** uses the catalog, base and frozen location choice.
2. **geometry** adds the V5.1 neighbor and recency features.
3. **recovery** adds to geometry ten fast and slow history features inspired by
   spike trains and temporary detection loss, using at most 64 prior reports.
4. **context** adds to geometry duration surprise, local interval variation at
   8 and 32 neighbors, adjacent-event persistence and local activity contrasts
   (1 vs 5 and 5 vs 25 km over 1 and 7 days relative to the rest of the past year).
5. **v52** averages the intensities from geometry, recovery and context equally.
   No fitted weights, task switching or test-time model selection.

Primary comparisons are v52 versus adaptive ETAS, v3 and geometry. Also report
each arm versus adaptive ETAS and each new feature family versus geometry. Use
exp(total log-score difference / number of recorded events), including the
integrated count penalty. Report 95% paired time-block bootstrap intervals
(2,000 draws, seed 1, 30 and 180 days), and control Monte Carlo standard errors.
The seven tasks overlap. Do not pool them as independent replications.

The research target is at least 1.5 times adaptive ETAS and an improvement over v3
on every task. Examine geometry separately to isolate the added value of the new
features. Any deployment decision requires independent evaluation.
