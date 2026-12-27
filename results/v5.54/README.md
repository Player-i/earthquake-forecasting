# V5.54: the completeness gate left the model almost unchanged

[Protocol](../../forecast_v554/PROTOCOL.md) · [Release lock](https://github.com/Player-i/earthquake-forecasting/commit/38d32f6610eb7b8629ecfc14dc67c7d4a7be5894) · [Scores](summary.csv)

The frozen small-report timing likelihood modified only one of 88
primary forecasts and gave a tiny loss versus V5.47. It did not beat
V5.29. This result does not validate a small-earthquake timing signal.

| Reference | Joint ratio (paired 95%) | 98.333% lower endpoint |
|---|---:|---:|
| usgs | 1.03914 (1.01835–1.06351) | 1.01494 |
| half | 1.01513 (1.00521–1.02662) | 1.00358 |
| always_local | 1.00705 (1.00656–1.00774) | 1.00646 |
| full_signal | 1.00003 (1.00000–1.00009) | 1.00000 |
| gate | 1.00013 (0.99522–1.00766) | 0.99458 |
| mixture | 0.99997 (0.99990–1.00000) | 0.99988 |
| nested | 0.99288 (0.99153–0.99367) | 0.99112 |
| no_small | 0.99997 (0.99990–1.00000) | 0.99988 |
| persistent | 1.00964 (1.00287–1.01884) | 1.00184 |
| ungated | 1.00476 (0.99901–1.01308) | 0.99814 |

88 of the 100 releases met the five-minute index lead. The primary
sample contains 30 mainshocks, 30 paired groups, 1 M3+ windows and 0 M4+ windows.
The USGS joint Brier was 0.02040 and challenger 0.01047.
The log gain versus USGS was 3.378 nats; active windows gained
0.043, quiet windows 3.335. The perfect-classifier ceiling
was 1.073×. The strong completeness restriction and sparse
reports greatly limit what was tested. All raw observations are
original inputs; verification uses the revised catalog. No external
replication or live performance claim.

## Reproduce

Use the V5.23 pinned data and Python 3.12, NumPy, pandas, SciPy, pytest,
curl. Store original payloads outside Git.

~~~bash
work=$(mktemp -d)
python -m forecast_v553.cohort "$data" late "$work/late.csv"
cmp "$work/late.csv" results/v5.54/screen.csv
python -m forecast_v523.fetch "$work/late.csv" "$work/meta" "$work/idx54.csv"
python -m forecast_v523.download "$work/late.csv" "$work/raw" "$work/digest54.csv"
python -m forecast_v554.study "$data" "$work" verify
python -m pytest -q forecast_v554
~~~
