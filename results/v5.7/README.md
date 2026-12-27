# V5.7 · More than one direction

The new spatial model improved five of seven point estimates over V5.4.
Its median change was **+0.076%**. Only Salton Sea had a 95% block
interval entirely above a tie at both block lengths. The result falls
short of the replication screen. V5.4 remains the comparator.

| Grid | Catalog | V5.7 / V5.4 | Omit offsets under 0.5 km | V5.7 / adaptive ETAS |
|---|---|---:|---:|---:|
| 0.001° | ComCat M2.5 | 0.999613 | 0.999489 | 1.293842 |
| 0.001° | SCEDC M2.0 | 0.999752 | 0.999769 | 1.252475 |
| 0.001° | SCEDC M2.5 | 1.000764 | 1.000273 | 1.182414 |
| 0.001° | SCEDC M3.0 | 1.002185 | 1.002178 | 1.162039 |
| 0.0001° | White | 1.000019 | 1.000141 | 1.246617 |
| 0.0001° | San Jacinto | 1.000922 | 0.999364 | 1.314657 |
| 0.0001° | Salton Sea | 1.002240 | 1.001145 | 1.475328 |

The 0.5 km column also compares with V5.4. Four tasks beat both the
single-axis and rotated alternatives. The same four stayed positive after
omitting any one aligned 180-day group. San Jacinto reversed under the wider
distance exclusion. White's gain was smaller than the Monte Carlo standard
error. Neither a crossing nor a physical fault mechanism follows from these
comparisons. The [protocol](../../forecast_v57/PROTOCOL.md) explains the
diffusion MRI analogy, angular moments and controls.

The model improved the event term on all seven tasks, but also raised
the integrated count on every task. On ComCat, 56.30 nats of event reward
cost 64.78 in added exposure. The two losses were on tasks where the V5.5
adaptive pool had helped. Those observations motivate checking composition
and overall calibration separately. All seven tests have informed development.

See [paired intervals](benchmark/summary.csv), [event and exposure
terms](benchmark/effects.csv) and [omission checks](benchmark/diagnostics.csv).
Use the [V5.5 benchmark setup](../v5.5/README.md) and its local panels.

```bash
python -m forecast_v57.run --cache "$cache" --output "$cache/v57"
python -m pytest -q forecast_v57
python -m forecast_v55.verify v5.5 v5.6 v5.7
```

The last command needs no panels. It verifies source and output hashes,
replays the paired scores and intervals from the blocks, checks reward
minus exposure and reproduces both detector reports from their ledgers.
Monte Carlo standard errors are protected by checksums. Recomputing them
requires pointwise controls.
