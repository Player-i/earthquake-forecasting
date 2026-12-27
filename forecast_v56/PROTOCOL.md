# V5.6 · Is the count right?

V5.5 earned some event log score but paid much of it back in predicted
counts. Use the same seven historical panels and V5.4 reference. Keep
all older results. The V5.5 motion and pooling changes are both off.

At the start of day d let N count the reports in [d−30,d) and let E
be the causal regional ETAS integral over the same days. Use the regional
ETAS parameters fitted before the test and all available earlier reports.
Multiply V5.4 by (N+20)/(E+20) all day. This approximates a shared count
error. E is the regional ETAS expectation, not the V5.4 expectation.
Never feed the full-period integration draws or scores back into the rate.

Compare to V5.4 and to a stale control applying the same rule on [d−60,d−30).
Test stale against V5.4 too. For both rules record mean and extremes over
calendar days. Use the [same scoring](../forecast_v55/PROTOCOL.md) and
require all seven gains against V5.4 and at least five 95% intervals
excluding one at both block lengths before considering replication.
Use the stale comparison to check whether recency itself is helpful.

Independently bound the empirical score of every static convex combination
of the six V5.4 arms, even if the weights could be chosen with hindsight
per task. See bound.py for both inequalities. Compare this ceiling against
the 1.5× adaptive ETAS research target. Never use these derivatives to tune
the models. They use test reports and integration controls.

Freeze this protocol before evaluating either rule or the ceiling.
The [station follow-up](DETECTION.md) is a separate detection experiment.
