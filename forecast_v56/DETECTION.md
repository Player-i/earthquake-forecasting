# V5.6 secondary detector experiment

The V5.5 global soft cutoff could never accept a center containing even one
station at or below the provider threshold. This follow-up was designed
after seeing that result and before scoring the new rules. The same four
test sequences have been used before. This is exploratory.

## Inputs and local normalization

Repeat [V5.5](../forecast_v55/WEAK.md) with the same archived waveforms,
model, split, post-event windows, shams and strengths. Keep the 2,501
interior P scores per station. The detector gets no origin, expected arrival,
station location, level, noise metadata or paired sham. It scans all centers,
using a five-second window centered at each sample, clipped at both edges.

For each station and recording set x = ln(max(P, 1e-8)). Compute m, the
median of x, and s = max(ln 2, 1.4826 times median absolute deviation from
m), using the full interior before taking rolling maxima. For each center
take a = asinh(max(0, (max_window(x) − m) / s)). This measures relative
peak prominence against a local score distribution. The baseline includes
the signal under test. It is neither a pre-event noise measurement nor a
real-time estimate.

## Rules

* **Relative** sums the two smaller a values at each center and takes the
  maximum over centers. A single station cannot produce an alert alone.
* **Gated** sets a to zero wherever that station's local maximum P is at or
  below the provider threshold. Keep m and s unchanged and rescan. This
  removes weak candidates without changing the normalization.
* **Slide** shifts the three a series circularly by 0, +833, −833 samples in
  input order before pooling. It preserves station evidence while disrupting
  alignment. Nonstationary backgrounds make this an imperfect timing null.
* **Hard** repeats the V5.5 maximum second-largest station P score.

## Paired comparisons

Calibrate each rule separately. Alert strictly above its 17th-highest
calibration sham score (at most 16/320), then freeze that cutoff. Report
ties and actual sham alert rates. On test report new alerts, lost alerts,
their difference per injection, and the fraction of injected scores above
the paired sham with half credit for ties. Also count new relative alerts
that fail when the gate is imposed at the **same relative cutoff**, in
addition to evaluating the independently calibrated gated rule.

The primary comparison is relative minus hard in net alert change across
the 960 weak injections (0.5, 1, 2 equally weighted). Show both controls,
all six strengths, weak results by delay bin, sequence, and leaving out
each sequence. A benefit also present after time shifts does not establish
coincidence. Repeated probes and overlapping windows are dependent. Shams
can contain real events. Results concern window discrimination only and
cannot establish timing, additional earthquakes or forecasting skill.
