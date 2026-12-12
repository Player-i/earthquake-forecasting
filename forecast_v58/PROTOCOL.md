# V5.8 · Can calibration and directional information work together?

Exploratory design after examining V5.5–V5.7 on all seven tasks. The
aggregate V5.4 control masses implicit in the V5.5 support diagnostics
suggested overprediction across tasks. V5.7 raised the count further.
The V5.5 adaptive pool helped on both tasks where V5.7 lost. These findings
motivated this design. The full test data influenced the choice of a blanket
5% reduction. This is development data, even if all calculations below are
frozen before the run. No claim of independent confirmation is possible.

1. Use the V5.5 adaptive pool without motion. Multiply by
   (1 + 0.125 A₂ + 0.075 A₄) with the V5.7 definitions and 0.2 km exclusion.
   Halve both coefficients to temper the two observed spatial losses.
   This is the unscaled combination. The primary V5.8 candidate multiplies
   it by 0.95 on every task and at every time.
2. Test 0.95 and 1.05 times V5.4 separately. Compare the primary to V5.4,
   to 0.95 times V5.4, to the unscaled combination and to adaptive ETAS.
   Compare the unscaled combination to V5.4 and the pool. Do not attribute
   any gain from overall rate scaling to improved spatial discrimination.
3. Separately run the [inverse-multiplier feedback](FEEDBACK.md), the
   stale and clipped raw controls on V5.4. These adaptive rules never
   use evaluation controls. The first 60 test days stay neutral.
4. For each task let M be the estimated V5.4 test exposure and N its
   observed count. Record the hindsight ceiling for a single scale change,
   exp(log(N/M) − 1 + M/N). This follows by maximizing N log r − (r−1) M
   at r=N/M. No task-specific fitted r enters a forecast.

Use the [paired protocol](../forecast_v55/PROTOCOL.md). Report both block
lengths, Monte Carlo errors, each task and changes in expected count.
Require positive gains on all tasks and at least five intervals above one
for each block length before considering independent replication. Check
whether deleting any aligned 180-day group can erase the full gain.
This screen cannot correct post-selection bias. Retain V3 as the project
reference and V5.4 as the matched comparator regardless of outcome.
