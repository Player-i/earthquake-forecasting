# V5.26 · The cost of underestimating active sequences

[Protocol freeze](https://github.com/Player-i/earthquake-forecasting/commit/9989b4f56a643dd238002f633c7e0bf0b85ff4c6) · [All strata](summary.csv) · [Source and controls](../v5.23/README.md)

In January–September 2026 the V5.23 count model gained on quiet
weeks and lost on weeks with a recorded aftershock. Gain is the geometric
mean probability ratio for the observed binary outcome versus the issued
USGS forecast. Positive log differences favor the count model.

| Weekly target | Hits | Hit nats | Quiet nats | Gain (paired 95%) |
|---|---:|---:|---:|---:|
| M3+ | 18/67 | −9.54 | +12.07 | 1.038 (0.899–1.198) |
| M4+ | 7/67 | −11.98 | +3.55 | 0.882 (0.733–1.026) |

In the 59 cases with zero prior M4+ observations, the model expected
0.34 positive weeks, USGS expected 3.99 and four occurred. Those four
hits cost 11.16 nats. This motivates testing whether M3+ observations
can improve M4+ probabilities. **The V5.23 superiority criterion still
fails.** V5.26 is diagnostic and introduces no new selection rule.

One-day gains were 1.079 (0.979–1.182) at M3+ and 1.015 (1.001–1.027)
at M4+. Only two one-day M4+ windows had hits. The daily probabilities
come from the pinned archive's issued rows without fresh authentication
of daily fields against raw products. These are previously examined
sequences, with many overlapping subgroup comparisons and possible
catalog incompleteness. The intervals are pointwise. All 152 circles
are separate under the seven-day space-time overlap rule.

## Reproduce

Follow the [V5.23 archive steps](../v5.23/README.md#reproduce) through
the assignment of `data`, then run from the repository root.

~~~bash
python -m forecast_v526.analyze "$data"
python -m pytest -q forecast_v526
~~~

This verifies the 608 counts, V5.23 weekly agreement and the saved
88 summary rows. The earlier panel spans December 2024–November 2025.
December 2025 remains excluded. Bootstrap intervals use 10,000 paired
draws with seed 523.
