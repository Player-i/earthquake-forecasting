# V5.9 · Does V5.8 transfer to six later years?

Freeze the V5.8 parameters and the following comparisons before scoring any
new period. No model changes in this version. The seven-task development
result cleared the internal replication screen. The three SCEDC benchmarks
end on 2020-01-01. Extend their histories through 2025 and test
**2020-01-01 inclusive to 2026-01-01 exclusive**, all UTC. Previous
historical-release studies have seen parts of these catalogs on different
tasks. This is a retrospective temporal transfer check. It is not pristine
validation, a live forecast, or evidence for the other four datasets.

## Construct the three panels

* Retain the original SCEDC M2.0, M2.5 and M3.0 polygons, each training
  window ending 2014-01-01, parameters and six intensities. Use the
  [V5.4 fitting pipeline](../forecast_v54/benchmark.py) with the original
  recovered inputs. Retain 2014–2019 as history, with no additional fitting.
  Never replace the training cutoff with the 2020 evaluation boundary.
* Append six consecutive annual reference releases from the V5.4
  [release manifest](../forecast_v54/releases.csv). Use the original
  SHA-256 checks and local earthquake selection (eq, l). The older
  EarthquakeNPP input includes other event types. This cleaner target is
  a deliberate distribution change. Filter raw magnitude at 2.00 first,
  then apply the original rounding and thresholds. Clip to the benchmark
  polygon before rounding locations to the 0.001° reporting cells.
* Use these revised annual reports at origin time, as in historical NPP
  scoring. No corrections for reporting delay. Retain all strictly earlier
  catalog history. Start the V5.5 pool state neutral on 2020-01-01.
  Create fresh control draws at five per regional expected event with seed
  104. Regenerate event-cell masses for both ETAS models. Never update
  forecasts from integration controls, the target magnitude or simultaneous
  reports.

## Decision

Primary comparisons are V5.8 against V5.4 and against the 0.95-scaled
V5.4. Show the unscaled combination, the scale-only comparison, and both
V5.4 and V5.8 against adaptive ETAS. No refitting the scale. Use the same
30- and 180-day paired uncertainty and Monte Carlo errors. Report each
task, number of reports, score decomposition and total estimated counts.

Require a positive full effect on all three thresholds and intervals above
one for at least two at both block lengths to call the total gain replicated
on this later panel. Apply the same screen separately to the increment
above the scale-only arm. The tasks overlap and are not three independent
experiments. Report all failures. Keep the standing project reference.
