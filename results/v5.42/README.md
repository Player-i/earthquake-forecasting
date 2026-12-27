# V5.42 · Autumn transfer had no recorded M3+ hits

[Model and release lock](https://github.com/Player-i/earthquake-forecasting/commit/496f74aefded4002fc4dea5f29ab80e486f13ab1)
· [Verification hashes](https://github.com/Player-i/earthquake-forecasting/commit/cd1066a98dd84a160f5cebaad6bc4c9711fb07af)
· [Full scores](summary.csv)

All ten verified weeks had no M3+ earthquakes in the original circles.
This sample cannot test whether integrating uncertainty in the M4 share
helps capture large events. The candidate retained V5.41's M3 probabilities,
so their observed joint log scores were identical. No promotion.

| Reference | Weekly maximum ratio (paired 95%) | M4+ ratio |
|---|---:|---:|
| Issued USGS | 1.122 (1.025–1.249) | 1.00347 |
| V5.29 | 0.992 (0.990–0.993) | 0.99805 |
| V5.41 | 1.000 (1.000–1.000) | 1.00027 |

Joint Brier was 0.0105 for V5.42, 0.0090 for V5.29 and 0.0761 for USGS.
The joint ceiling was 1.192× against USGS. The 95% intervals resample
ten quiet weeks and say nothing about how these models score a hit.

Of 21 mainshocks in the V5.24 discovery screen, two had no qualifying
issue, five were outside the target dates, three were indexed too late
and one duplicated an earlier sequence. Ten met the constraints. Shortest
eligible lead was 535.538 seconds. This sample extends the timing of V5.24
on familiar sequences. No forecast was issued live. Keep this period
separate from the three later-lag trials.

## Reproduce

Use [V5.23 data](../v5.23/README.md#reproduce) for prior coverage,
Python 3.12, NumPy 2, SciPy, pandas, curl and pytest. The raw USGS
responses were kept outside Git. Replaying the hashes requires exact
response bytes, including server timestamps. Re-queries may differ.
Use a new directory for fresh responses. Never overwrite a prior ledger.

~~~bash
work=$(mktemp -d)
python -m forecast_v542.cohort "$data" "$work" retrieve
python -m forecast_v542.cohort "$data" "$work" screen
cmp "$work/screen.csv" results/v5.42/manifest.csv
python -m pytest -q forecast_v542
~~~

For an exact replay point work to the original external cache containing
the meta and raw directories plus the ten .targets files. Run

~~~bash
python -m forecast_v542.replay "$work" verify
~~~
