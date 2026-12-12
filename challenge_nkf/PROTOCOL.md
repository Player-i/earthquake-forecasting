# Adapted ST-NKF challenge on Southern California M3.0

This extension follows the existing Deep-STPP comparison. Its original
scores, V5.10 and the ETAS results are already known. Freeze these choices
before evaluating this additional challenger.

* Use the same rounded SCEDC M3.0 catalog, millisecond timestamps, no
  location jitter, longitude/latitude rectangle, 0.001° clipped cells and
  86 consecutive periods as in [track B](../forecast_external/PROTOCOL.md).
  Keep earlier magnitudes in the history. Use days and an equirectangular
  plane in km at 34.5° N with Earth radius 6,371 km.
* Implement the three neural kernels of [Zhan et al.](https://doi.org/10.1029/2025JH001110)
  in CPU PyTorch, based on the [pinned source](https://github.com/zhancx-edu/NeuralKernelFunction/tree/febc15aefc316cf128ea217bbd60321c88fbaab1).
  Retain nonnegative weights, five 32-unit hidden layers, neural radial
  and temporal CDFs and magnitude productivity, a uniform EM-updated
  background, 1,142 previous events, Adam at 0.005 and minibatches of
  128. Use training maxima for normalization, lookup tables in training,
  whole-plane triggering during fitting and a 25 m minimum radius for
  the point-density training proxy at repeated locations.
* Fit on 1985–2004. For each of seeds 1, 2 and 3 select the lowest
  2005–2013 validation loss over up to 60 epochs with patience 20.
  Designate the best seed by that same criterion before scoring.
  Use 2014–2019 only as history in this new fit.
* Evaluate cell mass and regional exposure, including all quiet time,
  from January 2020 through November 2026. Compare raw and matched
  completed-block count adjustments for every seed. Report results
  separately for 2020–25, January–November 2026 and November alone
  with the same log likelihood ratio per report as the original track.
  Keep numerical checks and failures. Do not select on test performance.

This tests an adapted neural architecture. The published implementation
uses TensorFlow, a different input catalog and observation conventions.
No worldwide or prospective inference follows from this panel.
