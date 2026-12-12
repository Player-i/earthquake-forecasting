# V5.10 · Learn a rate correction only after each forecast block closes

Freeze after the first V5.9 M3.0 result, before any V5.10 scoring or access
to M2.0 and M2.5 V5.9 results. The M3.0 gain came almost entirely from the
5% change in total intensity. V5.6 tried to adjust the wrong forecast's
exposure. V5.10 estimates the exposure of V5.4 itself with independent
samples. No change to its conditional location distribution.

## Design

Use all three [later SCEDC panels](../forecast_v59/PROTOCOL.md), their
training, histories and evaluation rules unchanged. No tuning across
thresholds. Divide the evaluation period into consecutive 30-day blocks.
Score the final two days but do not use them to adjust earlier forecasts.

At the end of completed block i, draw independent integration points from
regional ETAS within that block, with seed 5100+i (zero-based) and two
draws per expected regional report, rounded. Apply the V5.4 reporting-cell
and history rules to those queries. Multiply their V5.4 multipliers by
their block-specific integration weights and sum to estimate M_i. Let N_i
be the observed count. Include quiet blocks. At the start of block j set

$$
s_j = \operatorname{clip}\left(
\frac{200+\sum_{i<j}N_i}{200+\sum_{i<j}M_i},\ 0.6,\ 1.5
\right).
$$

Use V5.4 × s_j throughout block j. Start at one. Use the original unscaled
V5.4 for every exposure estimate, including after an adjustment. Keep all
assessment samples, weights and scores out of the update. These depend
on the full evaluation window. Report an independently seeded sensitivity
run using 6100+i. Do not select a seed, blend them or tune the prior.

## Comparisons

Primary comparison is V5.10 versus 0.95 × V5.4. Also report V5.10 versus
V5.4, V5.8 and adaptive ETAS, and the second stream versus 0.95 × V5.4
and V5.4. Use the same paired block bootstrap and Monte Carlo estimates.
The latter condition on the realized scale path. The seed check probes
its noise but two streams cannot characterize all uncertainty.

Require all three primary gains positive and at least two intervals
above one at both block lengths, with all three secondary-stream gains
positive against the fixed 0.95 scale, to warrant fresh replication.
These are overlapping revised catalogs. M3.0 partly motivated the update.
Only quantities from this later time range are comparable here. The
seven original development tasks retain their published results.
