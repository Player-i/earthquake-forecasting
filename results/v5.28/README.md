# V5.28 · Does local seismicity reveal a useful direction?

[Protocol freeze](https://github.com/Player-i/earthquake-forecasting/commit/844776f40069b28e3a5625e41f4080ad141cd959) · [Paired estimates](summary.csv) · [Block ledger](blocks.csv)

**The directional correction failed.** Relative to the isotropic
V5.27 control, it lost 0.431 nats on 169 targets in January–November
2026 and gained 1.980 on 1,050 in 2020–25. Both paired intervals
include parity. Keep the isotropic control.

| Aligned relative to | Jan–Nov 2026 | 2020–25 |
|---|---:|---:|
| Isotropic | 0.9975 (0.9824–1.0125) | 1.0019 (0.9978–1.0064) |
| Rotated 90° | 1.0038 (0.9738–1.0341) | 1.0085 (1.0004–1.0176) |

The direction uses already available neighboring reports at each
parent's entry time. This tests one proxy for a local axis. It leaves
open mapped fault orientation and updating from early aftershocks.
Each angular perturbation integrates to zero on complete rings, so
the expected count stays fixed. Doubling the reporting-cell quadrature
order changed each panel total by less than 0.001 nats. The
[V5.27 data and uncertainty limitations](../v5.27/README.md) apply.

After building the V5.27 catalog, run the following from the root.

~~~bash
python -m forecast_v528.run "$tmp/events.csv"
python -m pytest -q forecast_v528
~~~
