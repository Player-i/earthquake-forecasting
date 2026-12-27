# Expanding-window ETAS on Southern California M3.0

Refit regional and adaptive ETAS with the historical configuration,
auxiliary period, 1985 start, initialization, adaptive k and floor. Expand
the fit to [1985-01-01, 2020-01-01), then [1985-01-01, 2026-01-01)
in UTC. No warm start or hyperparameter selection. Preserve 0.001 degree
clipped reporting cells, magnitude rounding, 86 blocks and all charges.

Include raw scores, matched online count updates with cumulative own
exposure from earlier blocks across refits, and a reset-to-one variant
at each refit. Compare V5.10 with the strongest fixed rival from six
prior ETAS, two Deep-STPP and six new variants for each of 2020–25,
January–November 2026 and November 2026. Compute 30/180-day paired
descriptive intervals for 2020–25 via 2,000 draws, seed 1.
The earlier results are already known. This is a retrospective diagnostic.
