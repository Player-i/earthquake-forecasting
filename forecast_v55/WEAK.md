# V5.5 weak evidence across stations

Written before scoring these rules. This reuses V5.3 waveforms, injections
and a previously examined split. It is an exploratory detector comparison.
Can we distinguish a window containing a weak injected signal from its
unchanged recording without being told when the signal arrives?

## Data

Reuse [V5.3](../forecast_v53/PROTOCOL.md), including input checks, scaling,
seed 5301, eight sequences, 80 windows per sequence and three stations.
Use only the post-event backgrounds for detection. The week-earlier records
still define the amplitude scale. Use the first four sequences to calibrate
and the last four to evaluate. Primary strengths are 0.5, 1 and 2. Also
report 4, 8 and 16 as stronger probes. Count each original sham only once
per window when calibrating. There are 320 shams in each split.

## Scan rules

Pass only the three 30.01 s recordings to the detector. Use the checked
PhaseNet INSTANCE v2 model and preprocessing from V5.3. Remove the
250 blinded samples at both ends. At each remaining sample, take each
station's maximum P score within ±250 samples, clipped at the edges.
The resulting three numbers are p. Use all 2,501 centers. Neither the
origin, travel times, injection labels, station coordinates nor a paired
sham is supplied to a scan. For each rule take the maximum over centers.

* **Hard** uses the second largest p. A threshold on this score requires
  two stations to cross that threshold within five seconds. It recalibrates
  the hard threshold for this task, independent of the V5.3 picking rule.
* **Soft** takes the geometric mean of the three p/(p+t) values, where t
  is the provider's P threshold from the checked weights configuration.
* **Censored** uses the soft rule after replacing p below t by t. This
  removes distinctions among subthreshold values while keeping larger ones.
* **Slide** uses the soft rule after circular shifts of 0, +833 and −833
  samples on the three local-maximum series in input order. This preserves
  the individual stations' score distributions and disrupts their alignment.
  Repeated signals, nonstationary noise and wraparound limit this control.

## Decisions and checks

For each rule, alert strictly above its 17th highest calibration sham
score, allowing at most 16/320 alerts (5%). Freeze this cutoff. Report
ties, realized sham alert rates and injected alert rates. A sham can
contain real seismic activity. Its alert rate measures responses to windows
without the added signal, not false earthquake reports per day.

The primary comparison is **soft minus hard** in the change in alert rate
from sham to injection on test, averaging equally over the three weak
strengths, 80 windows and four sequences. Count both new and lost alerts.
Show the two controls, individual strengths, delay bins and sequences, and
leave-one-sequence-out sensitivity. Also compare each injected score against
the 16 highest test sham scores for its own rule, averaging wins with
half credit for ties. This secondary ranking check compares the difficult
end of the sham distribution without changing any frozen decision.

Overlapping windows and repeated injections are dependent. The four test
sequences are four cases. A better window score cannot establish accurate
event timing, detection of missing earthquakes or a forecast improvement.
