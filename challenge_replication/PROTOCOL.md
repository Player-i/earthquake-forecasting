# Independent rerun of the Southern California M3.0 panel

Treat every prior score as known. Freeze the V5.10 and six ETAS methods
at ea503e995ad6e51aeac30efd12b3e9c8e2d6bab4. Refit from pinned catalog
inputs including both original training and calibration streams. Rebuild
the complete update history from 2020, without reading either historical
state or scores to generate forecasts. Use the two original assessment
samples (5 controls per expected event, seed 104 for each window) to check
the existing 86 blocks. Also compute four independent integration repeats
with seeds 93001–93004, 20 controls per expected event per window per
repeat. Keep the original as a replication target. Report the mean log
score across the four new runs and every repeat, and report any changes
in conclusions. The new integrations must not change event rewards,
calibration or any trained weight. Include final partial and empty periods.

Use the fixed 2020–25 and January–November 2026 windows. Compare to
the strongest fixed alternative by full log likelihood on the same records
and compute exp(total paired nats / report count). For the longer window
report paired non-overlapping 180-day resampling, 2,000 draws, seed 1,
reselecting the best fixed rival in each draw. Report leave-one-group-out
sensitivity. November is a subset, not an independent replication. Use
the other threshold results only as previously reported diagnostics.
These experiments are retrospective. A second implementation of scoring
in the same project cannot establish independent external replication.
