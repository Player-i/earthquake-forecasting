# V5.60 — clustering mechanism fails prespecified synthetic robustness gate

[Protocol freeze](https://github.com/Player-i/earthquake-forecasting/commit/f470165ca0c7cb744be5b747950a176f61ea364e) · [Aggregate synthetic scores](synthetic_summary.csv)

**No operational USGS comparison was performed.** This test uses five
independent simulated processes, 1,000 sequences each, all explicitly
frozen before the first simulation. The candidate is the equal
probability blend of unchanged V5.47 and the integrated Hawkes
branching model. V5.29 is the duration-matched zero-branch control.

| Simulated process | M3+ hits | M4+ hits | Joint nats/decision vs V5.47 (95%) | Joint nats/decision vs V5.29 (95%) | Active total nats vs V5.47 | Active total nats vs V5.29 |
|---|---:|---:|---:|---:|---:|---:|
| omori_null | 438 | 67 | -0.00628 (-0.01093, -0.00164) | +0.00008 (-0.00454, +0.00483) | -26.31 | +0.48 |
| short_hawkes | 474 | 106 | +0.02487 (+0.00993, +0.04086) | +0.01890 (+0.00620, +0.03141) | -59.04 | -13.41 |
| dual_hawkes | 622 | 219 | +0.01689 (-0.00457, +0.04038) | +0.07592 (+0.05662, +0.09597) | -76.14 | +46.90 |
| new_background | 718 | 140 | -0.04904 (-0.05794, -0.04022) | +0.09280 (+0.07439, +0.11221) | -67.56 | +102.53 |
| report_dropout | 499 | 102 | -0.00739 (-0.02379, +0.00941) | -0.01320 (-0.02499, -0.00103) | -92.40 | -46.72 |

The candidate failed the registered screen: losses on active windows,
negative null/background/dropout contrasts, and adjusted joint
intervals not separating it from V5.47 in the dual-timescale process.
In particular, the candidate gained on both branching regimes
against V5.29 but reduced observed-event probabilities relative to
V5.47. Positive quiet-window contributions do not compensate for this
failure under the prespecified criterion. Do not select a favorable
scenario or ablation after scoring.

The model integrates all future branching generations, including
those in the gap, using a backward no-hit equation. The historical
posterior exactly integrates latent immigrant assignments and Gamma
amplitudes. Separate numerical quadrature, discrete Volterra and
zero-branch tests passed. The simulated catalog is not physical
ground truth, uses unmarked offspring and independent magnitude marks,
no spatial effects, and deliberately simplified completeness; results
are only a falsification of robustness under the chosen assumptions.
Do not convert the simulation scores into a claimed USGS gain.

Reproduce:
```bash
python -m pytest -q forecast_v560/test_model.py
python -m forecast_v560.synthetic verify
```
The complete aggregate table includes uncertainty and ablations.
No raw synthetic or real catalogs or weights committed.
