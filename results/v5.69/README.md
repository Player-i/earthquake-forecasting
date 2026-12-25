# V5.69 · One hypothetical missing report could erase the 1.30× margin

[Protocol freeze](https://github.com/Player-i/earthquake-forecasting/commit/ad30857a558b2391bad238ee18bb53e18c62571c) · [All budgets and scenarios](summary.csv)

On each previously examined panel, a single missed event in the most
adverse window for each comparison could lower the point gain below
1.30×. Both models would fall below parity with one such change in
the earlier five months or two in the later nine. **There is no
evidence here that any of these events actually occurred.**

| Panel | Model | Recorded gain | Worst gain with one change (paired 95%) | Worst with two |
|---|---|---:|---:|---:|
| Five V5.63 windows | V5.29 | 1.384 | 0.864 (0.649–1.594) | 0.595 |
| Five V5.63 windows | V5.63 | 1.358 | 0.941 (0.720–1.623) | 0.663 |
| Nine V5.64 windows | V5.29 | 1.928 | 1.190 (0.803–2.047) | 0.757 |
| Nine V5.64 windows | V5.63 | 1.892 | 1.221 (0.828–2.097) | 0.813 |

Each gain is a geometric likelihood ratio versus issued USGS per
30-day maximum-class decision. Forecasts remain fixed. A hypothetical
missing earthquake may raise the class only when the new class starts
below the issue's Mcat. Removing this restriction left both crossing
budgets unchanged. Mcat does not establish the actual detection limit.
Each model faces its own worst case. Exact paired bootstrap intervals
recompute that worst case on each resample and describe variation across
these small panels only. This post-hoc sensitivity test provides no
independent validation or correction to the observed catalog.

## Reproduce

Rebuild the verified external caches as in [V5.63](../v5.63/README.md)
and [V5.64](../v5.64/README.md), preserving the original hashes.

~~~bash
out=$(mktemp -d)
python -m forecast_v569.stress "$data" "$work63" "$work64" "$out/summary.csv"
cmp "$out/summary.csv" results/v5.69/summary.csv
python -m pytest -q --import-mode=importlib forecast_v569
~~~
