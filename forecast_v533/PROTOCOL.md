# V5.33 · Does the delayed-parent comparison transfer to other catalogs?

Freeze before computing new scores. Preserve the established assessment
blocks and archived local learners in the December 12 Earthquake10x study.
This is a transfer of the V5.27 comparison design. The learner differs
by region. These revised catalogs and historical panels have been used
before. No issued forecast, prospective or worldwide inference.

* GeoNet, New Zealand, raw M≥4 with earlier M2–<4 delayed strictly
  one day. Prior history 2000–04, fit 2005–15, assess 2016–25. Compare
  late_joint (equal tree/neural average, primary integration, dense as
  sensitivity) on 0.001° cells. Its local features also use depth.
* CENC, southwest China, reported M3 (raw ≥2.95 per archive), raw M1–<2.95
  delayed one day plus the archived 1e−8 day guard. History 1971–85,
  fit 1986–2012, assess 2013–23. Compare lag1 geometry tree, dense
  integration with primary integration sensitivity. Use 0.01° cells.
  Require exact source hashes. Preserve a blocked arm if unavailable.

Use local pre-assessment regional ETAS for large triggers. For NZ use
V5.27 SCEDC_20 small kernel. For China extrapolate local regional slopes
to smaller magnitudes to avoid transferring a fit through 2013 into 2013.
Use origin age and strictly earlier availability. Calibrate nonnegative
uniform, large and small amplitudes over the local fitting period using
target-only integrated natural likelihood. Refit an ablation without small
parents. Use the original regional background count and NPP regional
integration. Verify against existing unscaled regional scores. Compare
two quadrature rules for cell integration, retaining higher precision.
For CENC also apply the learner's previous-block cumulative count rule
to both ETAS arms, adding 200 to counts and exposure, clipping the ratio
to [0.6,1.5]. Retain static ETAS ablations. No online updates in NZ.

Compute geometric gain per target for learner versus delayed ETAS, learner
versus large only, and delayed versus large only on all 30-day blocks,
including remainders. Preserve both numerical streams. Use V5.27 paired
circular block intervals, 10,000 draws with seed 527 at lengths 2 and 6.
Require primary lower two-block bound >1 and positive second-stream
gain on both panels to claim descriptive consistency. No pooled ranking.
