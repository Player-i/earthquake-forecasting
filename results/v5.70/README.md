# V5.70 · Six later USGS catalogs agree on the maximum class

[Protocol and issue hashes](https://github.com/Player-i/earthquake-forecasting/commit/40ddb4c4abb8ab40e43b5d7a993929492838e1e8) · [Eligibility](screen.csv) · [Paired recount](summary.csv)

**Zero of six covered monthly decisions changed class.** Both sources
recorded all six below M3. Five later technical catalogs were indexed
within seven days after the original end. The remaining release was
indexed 21.98 days after end. The locked source pairs from the later
issues were used exclusively for verification. Predictions were
reconstructed from the earlier issue pairs.

| Original panel | Covered | V5.29 / USGS on covered subset, either source (exact paired 95%) | V5.63 / USGS |
|---|---:|---:|---:|
| V5.63 | 2 of 5 | 1.088 (0.995–1.190) | 1.067 |
| V5.64 | 4 of 9 | 1.448 (1.011–2.073) | 1.418 |

These subset scores differ from the full-panel scores because the
coverage changed. Every paired ratio of new to original gain was
exactly one. A degenerate paired interval only describes identical
observed classes. Eight windows lacked qualifying full coverage,
including the only M3+ month. Do not infer completeness or independent
network verification. A useful next check is a separate regional
catalog with documented detection limits and compatible magnitude
reporting for those original regions. No forecasts were changed.

## Reproduce

Use the external archive and release caches in the [V5.63](../v5.63/README.md)
and [V5.64](../v5.64/README.md) instructions, including the locked V5.64
verification responses. No later technical catalog enters model fitting.

~~~bash
w70=$(mktemp -d)
python -m forecast_v570.cohort "$data" "$work63" "$work64" "$w70/screen.csv"
cmp "$w70/screen.csv" results/v5.70/screen.csv
python -m forecast_v570.check "$data" "$work63" "$work64" "$w70/raw" verify
OAF_ARCHIVE="$data" OAF_WORK63="$work63" OAF_WORK64="$work64" python -m pytest -q --import-mode=importlib forecast_v570
~~~
