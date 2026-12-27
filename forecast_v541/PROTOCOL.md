# V5.41 · Should the persistent component be present?

At day 42 the V5.40 pulse lost to both the fixed floor and V5.29.
V5.38 gained on active weeks versus USGS in that panel. Test whether
a prior allowing zero persistent activity protects against excess
probability on quieter sequences while preserving sensitivity to
late activity. No tuning or issued USGS probabilities enter this model.

Use the day-56 reservation, verification, metrics, controls and
advancement rules of the [shared protocol](../forecast_v539/PROTOCOL.md).
There are 118 pre-index candidates, ordered CSV SHA-256
1e1914af872e4a228a885732137de99863d383bd802afb6af05bc7a8c2a3185d.
Lock eligible releases in Git before scoring. V5.29 remains incumbent.

## Forecast

Set equal prior odds on V5.29 (B=0) and V5.38 (B drawn from Gamma
with shape 0.1 and rate 35). Both use the same declining-rate prior
and mark thinning. For the latter model, let w0 be the posterior
probability of zero reports assigned to B among the issued M3+ times
through d. The corresponding likelihood term is the V5.29 history
likelihood times z=(35/(35+d))^0.1. Dividing by w0 recovers the
two-rate marginal likelihood, so the Bayes factor is z/w0.

For both thresholds mix V5.38 with weight z/(z+w0) and V5.29 with
the complementary weight. The mixture uses no exposure in the
unobserved gap and integrates over the full forecast week. Controls
include V5.29, V5.38, the V5.39 floor and V5.40 pulse. The latter
two are comparators only. Very sparse histories may leave model
probabilities close to their prior values.
