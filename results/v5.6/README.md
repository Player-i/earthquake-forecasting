# V5.6 · How much can the existing six forecasts improve?

**On these fixed evaluation panels, no constant blend of the six forecasts
can reach 1.5× adaptive ETAS on even one task.** This holds even with
different hindsight weights for every task. The result applies to nonnegative
weights summing to one and the original Monte Carlo integration points.
It places no limit on earthquake predictability or on new forecast models.

| Task | V5.4 vs adaptive ETAS | Upper bound for any fixed blend vs adaptive ETAS | V5.6 vs V5.4 | Stale vs V5.4 |
|---|---:|---:|---:|---:|
| ComCat M2.5 | 1.29434 | 1.30037 | 0.93452 | 0.98834 |
| SCEDC M2.0 | 1.25279 | 1.25682 | 0.89101 | 0.96979 |
| SCEDC M2.5 | 1.18151 | 1.19567 | 0.92840 | 0.99399 |
| SCEDC M3.0 | 1.15951 | 1.18099 | 0.95596 | 0.97963 |
| White | 1.24659 | 1.24825 | 0.95544 | 0.97633 |
| San Jacinto | 1.31345 | 1.31663 | 0.98746 | 0.99391 |
| Salton Sea | 1.47203 | 1.47399 | 0.94812 | 0.98497 |

Upper bounds round upward. Full precision is in the [diagnostics](benchmark/diagnostics.csv).
The incremental log likelihood for a mixture consists of a sum of concave
log terms minus a linear count penalty. A tangent at the equal mixture
bounds every alternative. A second inequality retains part of the curvature
of the logarithm, giving the tighter bounds above. See the
[derivation and implementation](../../forecast_v56/bound.py).
These are upper bounds, not achieved gains or confidence limits.

## The daily update lost

The recent 30-day count adjustment lost to V5.4 and to the stale update
on all seven tasks. Median loss against V5.4 was **5.19%**. Every task
paid a positive additional count penalty. On SCEDC M2.0 it cost 2,709
nats, overwhelming the 1,201 nats gained at observed events. The update
measures the mismatch of regional ETAS, which can differ from the mismatch
remaining after the learned correction. Retain V5.4. See the [frozen
protocol](../../forecast_v56/PROTOCOL.md), [paired results](benchmark/summary.csv)
and [event and count terms](benchmark/effects.csv).

## The locally normalized detector broke even

Among 960 weak injections in four previously examined test sequences, a
station rule normalized by local noise added four alerts and lost four.
None of the four additions required subthreshold evidence at the same
cutoff. The change versus the hard rule was +0.729 percentage points
because the hard rule lost seven. The time-shifted comparison added two
and lost zero. Unmodified test recordings triggered 17/320 relative alerts,
32/320 gated alerts, 5/320 time-shifted alerts and 3/320 hard alerts.
Each rule used 16/320 calibration alerts. The evidence does not support
a weak coincidence claim. A window response cannot establish a forecast gain.

See the [detector design](../../forecast_v56/DETECTION.md), [paired
results](detection/summary.csv), [cutoffs](detection/thresholds.csv)
and [blind window ledger](detection/ledger.csv).

## Reproduction

Use the two environments and inputs described for [V5.5](../v5.5/README.md).
In the benchmark environment reuse the local panels.

```bash
python -m forecast_v56.run --cache "$cache" --output "$cache/v56"
python -m pytest -q forecast_v56
```

In the waveform environment run the following with the same thread limits.

```bash
python -m forecast_v56.detector --data "$base/data" --output "$base/detection"
```
