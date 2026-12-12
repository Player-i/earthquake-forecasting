# V5.8 · A seven-task development gain

The combined model scored above V5.4 on all seven reused California tasks.
The median change was **+0.582%** in likelihood per report. The median
gain over adaptive ETAS reached **1.2581×**. The largest was **1.4806×**
on Salton Sea. No task reached 1.5×. The next step is to try to break
this result on later years.

**The development data influenced the model.** In particular, V5.4
estimated more events than appeared in all seven panels. This motivated
a 5% reduction across tasks. The [protocol](../../forecast_v58/PROTOCOL.md)
preceded the run but followed that observation. Intervals here do not
correct for model selection or overlapping catalogs.

| Task | Scale alone / V5.4 | V5.8 / scaled V5.4 | V5.8 / V5.4 | V5.8 / adaptive ETAS |
|---|---:|---:|---:|---:|
| ComCat M2.5 | 1.002788 | 1.000385 | 1.003174 | 1.298451 |
| SCEDC M2.0 | 1.003475 | 1.000465 | 1.003941 | 1.257722 |
| SCEDC M2.5 | 1.004915 | 1.002124 | 1.007049 | 1.189839 |
| SCEDC M3.0 | 1.000402 | 1.003685 | 1.004089 | 1.164247 |
| White | 1.009037 | 1.000159 | 1.009198 | 1.258059 |
| San Jacinto | 1.005382 | 1.000732 | 1.006118 | 1.321482 |
| Salton Sea | 1.004553 | 1.001263 | 1.005822 | 1.480601 |

The first two columns multiply to the third before rounding. The scale
alone produced the larger contribution on six tasks. The residual gain
after scaling had a median of +0.073%. It includes both adaptive pooling
and half-strength directional factors. Neither is constrained to conserve
the total rate. This comparison cannot isolate a pure location gain.

For the full model versus V5.4, 95% paired intervals excluded one on six
tasks at 30 days and seven at 180 days. Every point gain stayed positive
when any one aligned 180-day group was removed. Against scaled V5.4,
only SCEDC M3.0 and Salton Sea cleared both intervals. See [intervals and
integration errors](benchmark/summary.csv), [omission and count checks](benchmark/diagnostics.csv)
and [score components](benchmark/effects.csv).

The separate [feedback experiment](../../forecast_v58/FEEDBACK.md)
improved four tasks versus V5.4 but only two versus its stale control.
Its daily exposure uses the numerical regional ETAS integral. This
includes temporal interpolation and sampled boundary fractions even
where the panel code uses "exact" to distinguish it from the additional
Monte Carlo queries. No test controls update the daily forecast.

## Reproduction

Use the [V5.5 setup](../v5.5/README.md) and local panels. The final
verification runs offline without panels or waveform inputs.

```bash
python -m forecast_v58.run --cache "$cache" --output "$cache/v58"
python -m pytest -q forecast_v55 forecast_v56 forecast_v57 forecast_v58
python -m forecast_v55.verify
```
