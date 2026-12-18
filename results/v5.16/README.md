# V5.16 · Daily updates did not reliably improve V5.10

The [preregistered comparison](https://github.com/Player-i/earthquake-forecasting/commit/f59a38a814e0aa29dc51d3333488ca9144fd207c)
failed its replication criterion. Daily updates lost 0.45% in 2025 and
gained 0.90% in the shorter 2024 study. Both paired 95% ranges include
one. These are geometric joint likelihood ratios per M≥3 report in Southern
California, computed from integrated log scores including quiet days.

| Comparison | 2025, 47 weeks, 107 reports | 2024, 15 weeks, 42 reports |
|---|---:|---:|
| V5.10 daily / Sunday | 0.9955 (0.9605–1.0400) | 1.0090 (0.9859–1.0358) |
| Second calibration | 0.9968 | 1.0095 |
| Second assessment | 1.0019 | 1.0124 |
| Fixed 0.95 daily / Sunday | 0.9892 | 1.0067 |
| Unscaled daily / Sunday | 0.9867 | 1.0058 |
| Refitted adaptive ETAS daily / Sunday | 0.9825 | 0.9610 |
| V5.10 update gain / ETAS update gain | 1.0132 (0.9933–1.0334) | 1.0499 (1.0193–1.0858) |
| Daily V5.10 / daily fixed 0.95 | 0.9953 | 0.9822 |
| Daily V5.10 / best daily ETAS | 1.0300 (0.8316–1.2827) | 0.8848 (0.6820–1.2310) |

The strongest of eight daily ETAS competitors in both years was refitted
adaptive with online count calibration. The relative update benefit in
2024 came mainly from raw adaptive ETAS losing ground. It did not
replicate with a lower bound above one in 2025.

In 2025 daily updating raised expected reports from 92.03 to 96.49.
The weekly count term gained 5.16 nats, offset by a 5.64 nat loss in
the remainder. That partition is descriptive because daily forecasts
incorporate earlier observations in the same week. Changing integration
samples flipped the sign of the small net effect. Dropping the February
16 week affected by the February 21 truncated release gave 0.9957
(0.9587–1.0373). In 2024 the expected count moved from 33.29 to 33.97.

## Interpretation and data

These periods overlap previous research. The daily release policy is new.
Each Sunday starts with identical forecasts. The daily arm refreshes
history and eligible feedback at midnight UTC. The weekly arm retains
Sunday information with aging kernels. Both use the same daily integration
design, so learned weekly totals can differ slightly from V5.14–15 due to
fresh sampling. The frozen ETAS week totals reproduced across all 62 weeks.
The calendar includes repeated releases over daylight-saving transitions.
Annual revised labels, commit timestamps as release proxies, short panels
and shared sequences limit generalization. No operational claim follows.

The [2025](2025.csv) and [2024](2024.csv) daily ledgers use early for
Sunday and late for daily. The [39 paired contrasts](summary.csv) include
two-week block intervals, month deletions and within-resample ETAS
selection. No bootstrap draw had zero reports. See the
[protocol](../../forecast_v516/PROTOCOL.md) for the decision rule.

## Reproduce

From the repo root, replay the archived aggregate ledgers offline.
The first check uses the Python standard library alone. It verifies
the original weekly files by digest, matches the eight frozen ETAS
scores to 1e-8 nats per week, checks daily score identities and
recomputes the point ratios separately. It is an internal cross-check
and shares the same underlying forecasts.

```bash
python forecast_v516/independent.py
python -m forecast_v516.report
python -m pytest -q forecast_v513 forecast_v514 forecast_v515 forecast_v516
```

For full reconstruction use the [V5.14 environment](../v5.14/README.md)
and fresh output paths. The reported run reused the two local training
bundles after exact checks of fit metadata and historical feedback against
the prior run files. The commands below also refit those models.
Git commit times approximate publication. To verify the deadline manifests,
use a clone of SCEDC/SCEDC-catalogs with history through January 2026.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
git clone --filter=blob:none --no-checkout https://github.com/SCEDC/SCEDC-catalogs.git "$out/git"
for year in 2025 2024; do
  python -m forecast_v516.releases "$year" "$out/git" "$out/archive" "$out/$year.csv"
  cmp "$out/$year.csv" "forecast_v516/$year.csv" || exit 1
  python -m forecast_v516.run "$year" "$out/archive" "$out/scores" --workers 6
done
python forecast_v516/independent.py --folder "$out/scores"
python -m forecast_v516.report --folder "$out/scores" --write
python -m forecast_v516.report --folder "$out/scores"
```

Inputs and attribution follow [V5.14](../v5.14/README.md) and
[V5.15](../v5.15/README.md). No raw catalog or fitted model is included.
