# Symmetric training windows for the two boosted ETAS forecasts

The adaptive challenger trained through 2025 just beat frozen V5.10
on January–November 2026. This final post hoc test gives the regional
ETAS plus V5.10 boosting recipe access to the same recent observations.
Keep every rule of the [expanding-window challenge](PROTOCOL.md),
including the 2020 and 2026 cutoffs, fitting samples, history, scoring
cells, update streams, integration replicates and assessment windows.

Fit regional ETAS and the six correction learners from scratch at both
cutoffs, replacing only the ETAS family. Compare raw against raw, carried
updates against carried updates, and reset updates against reset updates.
Save both sides' full ledgers to allow all other pairings. Report the
strongest fixed entry on each side per window as a descriptive diagnostic.
Use 2,000 paired 180-day group draws with seed 1 on 2020–25, and keep
November as a subset of January–November. No test-based optimization or
replacement of the original fixed V5.10 comparison.
