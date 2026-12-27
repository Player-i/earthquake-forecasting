# V5.29 · Sharing evidence between aftershock magnitudes

[Protocol freeze](https://github.com/Player-i/earthquake-forecasting/commit/844776f40069b28e3a5625e41f4080ad141cd959) · [Paired results and ablations](summary.csv)

**The candidate failed its advancement rule.** It improved on V5.23 in
2026 but lost to issued USGS. On the earlier panel the ordering reversed.
The rule required positive mean log gains over both references on both
panels. The M3+ prediction is unchanged.

| Weekly M4+ panel | Hits | Expected V5.29 / USGS | Gain vs USGS (95%) | Gain vs V5.23 (95%) | Brier V5.29 / USGS |
|---|---:|---:|---:|---:|---:|
| Dec 2024–Nov 2025 | 3/85 | 6.79 / 10.78 | 1.061 (1.040–1.083) | 0.988 (0.983–0.993) | .0116 / .0234 |
| Jan–Sep 2026 | 7/67 | 5.45 / 8.06 | 0.953 (0.874–1.025) | 1.081 (0.993–1.208) | .0809 / .0734 |

V5.29 uses M3+ activity to constrain M4+ probability, with a fraction
estimated from the issued counts and reported catalog completeness.
On the seven 2026 hits this recovered 6.168 nats relative to V5.23,
at a cost of 0.965 nats on the other 60 weeks. Against USGS, the hit
deficit was still 5.809 nats and quiet weeks gained just 2.581 nats.

| M4+ ablation | Early gain vs USGS | 2026 gain vs USGS |
|---|---:|---:|
| Fixed one-tenth fraction | 1.076 | 0.957 |
| Completeness prior alone | 1.060 | 0.973 |
| Count shrinkage with constant prior | 1.078 | 0.930 |

None beat USGS in 2026 on mean log score. In that panel V5.29 gained
1.059× where reported completeness exceeded M4 (13 cases) and 0.929×
elsewhere (54 cases). Both intervals included parity. No ablation was
selected as a replacement.

Gain is the exponential of the mean paired natural log probability
difference for the observed binary outcome in each issued week and
region. Lower Brier is better. The 10,000 paired draws resample groups
of overlapping circles and weeks (seed 529). All groups were singletons
within each panel. Broader dependence may remain. The December 2025
embargo remains in place. Both panels informed earlier diagnostics, so
these estimates are exploratory. Only recorded outcomes are assessed.
Completeness metadata are taken from the version-matched archive.
The replay cannot establish real-time delivery or physical hazard gains.

## Reproduce

Follow the [V5.23 archive instructions](../v5.23/README.md#reproduce)
through extraction and assignment of the data directory. Run at the
repository root. The default command verifies the committed table.

~~~bash
python -m forecast_v529.model "$data"
python -m pytest -q forecast_v529
~~~
