# What can a burst of reports tell us?

The target is the rate of **recorded earthquakes**. A real increase in seismic
activity can coincide with a temporary fall in the probability of recording a
small event. A second complication is that the same average rate can conceal
different timing or spatial structure. V5.2 tests two families of features
against the same geometry model. A family comparison cannot establish which
individual mechanism helped.

## Recovery after a burst

[Post-spike history in retinal neurons](https://pubmed.ncbi.nlm.nih.gov/18650810/)
motivated fast and slow history filters. [Hainzl's analysis of short-term catalog
incompleteness](https://doi.org/10.1002/2016JB013319) gives a seismological
reason to allow both signs. The tree can learn a deficit of recorded events
after intense activity even when triggering is strong.

The [ten features](recovery.py) use the last 64 strictly earlier reports. They
include local and regional traces at 30 seconds and 30 minutes, two contrasts,
a magnitude-dependent decay, and the balance and timing of larger reports.
These times and the 20 km spatial scale are hypotheses. A larger recent event
can also be followed by many detectable aftershocks. No sign is imposed.

## Rate, rhythm and spatial concentration

The [nine context features](context.py) test four related questions.

| Question | Inspiration | Feature |
|---|---|---|
| How surprising is a quiet interval when the clock itself changes speed? | [Engle and Russell on transaction durations](https://www.nber.org/papers/w4966) | Compare elapsed time with an exponentially weighted average of completed gaps. Compare fast and slow averages. |
| Is the rhythm irregular even at constant mean rate? | [Shinomoto and colleagues on local variation](https://pubmed.ncbi.nlm.nih.gov/15649590/) | Average the squared relative difference of adjacent positive gaps among the nearest 8 or 32 past events, scaled by three. |
| Is the activity shifting inward, even when the surrounding region is quiet? | [Carandini and Heeger on divisive normalization](https://pubmed.ncbi.nlm.nih.gov/22108672/) | Compare the recent inner count with what the outer count implies under the previous local share, excluding the recent window. Use 1 and 7 days at two radius pairs. |
| Is the signal isolated or sustained? | [Barndorff-Nielsen and Shephard on bipower variation](https://academic.oup.com/jfec/article-abstract/2/1/1/960705) | Compare products of adjacent magnitude and distance weights with the sum of squared weights over the last 32 regional reports. |

These are adaptations. They do not reproduce the original domain estimators.
Every query uses its reporting cell center and the recovered prior catalog.
The trees and calibration weights are fit without test outcomes.

## Why an average can beat both new arms

Let G, R and C denote the geometry, recovery and context intensity multipliers,
and let P be their arithmetic mean. At each report, log P is at least the
average of log G, log R and log C. Expected counts are linear in intensity.
Consequently, writing D for a paired full log-score difference per event,

    D(P,G) = [D(R,G) + D(C,G)] / 3 + J

where J is the mean over events of log P minus the mean of the three log
multipliers. This nonnegative term measures how much averaging helps compared
with the mean constituent log score. The pool can still lose to geometry.
A positive J by itself gives no evidence for a new physical precursor.

## Next discriminating experiment

An idea from [synthetic-source injection in astronomy](https://arxiv.org/abs/2501.05683)
could separate detection loss from changes in seismicity. In an offline copy of
archived station waveforms, inject known small-event signals at randomized delays
and magnitudes, then run the original detector without telling it the injection
times. Compare recovery during bursts and quiet periods. Hold out entire sequences
and stations, preserve the real noise, and record false associations on
injection-free segments. Fit detection probabilities only on the calibration split.

A detection explanation predicts the largest deficits where injection recovery
also falls. A deficit that survives on a magnitude range with near-complete
recovery would call for another explanation. This experiment needs waveform and
detector data beyond the benchmark catalogs. A later forecasting test should
also preserve issue-time catalog versions and arrival delays.
