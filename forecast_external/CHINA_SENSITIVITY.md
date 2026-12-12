# Additional control after seeing the initial CENC comparison

The original China comparison gave 1.78931× against the best of six ETAS
configurations. The published and two local fits all reached the lower
parameter bounds log10(d) = −4 and gamma = −1. A fitted point-density
model can concentrate too strongly on the grid of historical epicenters
even when all models are later evaluated correctly over reporting cells.

Add two fits without changing V5.10 or the reported assessment sample.
For both, use the *same* seeded realization of independent uniform offsets
in [−0.005, 0.005) degrees on each axis of the pre-2013 catalog. Use seed
1986 once. Keep locations within their reported cells and the polygon.
Fit regional and adaptive ETAS as before, retaining the perturbed background
map for the latter. Restore the actual reported histories for the triggering
calculations. Do not perturb any test target. Score both forecasts with
and without their own completed-block count adjustment on the same cells,
against the original V5.10 ledger. Recompute the best of all ten full-period
alternatives, including any loss. Report the result as a post-hoc sensitivity.

A separate numerical check changes assessment integration to seed 875321
and ten draws per expected report. Keep the precommitted assessment primary.
