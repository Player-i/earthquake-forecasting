# V5.48 · Always including the recent background failed to transfer

[Protocol](../../forecast_v548/PROTOCOL.md) · [Release lock](https://github.com/Player-i/earthquake-forecasting/commit/ca268751f10d8c906198f62494e69a1307d48947) · [Full comparisons](summary.csv)

The V5.47 ablation that scored highest in its original study lost to
the V5.47 mixture on these other mainshocks. On 66 monthly decisions
the forced component gained 0.177 nats on active windows relative to
the mixture and lost 0.911 on quiet ones. **Do not adopt V5.48.**

| Reference | Joint ratio (paired 95%) | 98.333% lower endpoint | M3+ ratio | M4+ ratio |
|---|---:|---:|---:|---:|
| usgs | 1.098 (0.999–1.222) | 0.982 | 1.060 | 1.031 |
| half | 1.035 (0.974–1.114) | 0.963 | 1.007 | 1.026 |
| gate | 0.970 (0.959–0.980) | 0.956 | 0.970 | 0.988 |
| mixture | 0.989 (0.986–0.993) | 0.985 | 0.989 | 0.996 |
| nested | 1.000 (0.955–1.082) | 0.950 | 0.976 | 1.021 |
| persistent | 0.987 (0.979–0.993) | 0.977 | 0.983 | 0.998 |
| slope | 0.993 (0.955–1.057) | 0.950 | 0.973 | 1.014 |
| split | 0.988 (0.980–0.993) | 0.977 | 0.983 | 1.001 |
| ungated | 0.978 (0.969–0.985) | 0.966 | 0.976 | 0.993 |

The ratios compare the geometric mean probabilities assigned to the
observed maximum category, including quiet windows. The binary scores
evaluate each threshold separately. One of 67 products was indexed
after its start. All eligible releases had at least 310.603 seconds
of lead, so the five-minute sensitivity sample is identical. These
are new monthly windows on 17 mainshocks outside V5.47, with earlier
weeks studied in V5.31. Eight windows reached M3 and four reached M4.
The bootstrap resampled 17 groups. Verification used the revised
catalog, original cells and depth bounds. Product indexing is only
a proxy for availability. No external team has replicated this result.

Versus issued USGS the primary ratio was 1.09784× (95% 0.99945–1.22247).
The Brier score was 0.1107 versus 0.1774. Equal mainshock weighting
gave 1.084× and leaving each group out gave 1.060–1.121×. Quiet windows
added 6.49 nats and active windows lost 0.33. The best possible ratio
against USGS was 1.361×. The V5.29 ratio was 0.99959×.

The unchanged V5.47 mixture scored 1.110× versus USGS (95% 1.012–1.234)
as a secondary comparison. Its adjusted lower endpoint was 0.993 and
active windows lost 0.505 nats. This supports testing duration transfer
without forcing the recent background. See [V5.47](../v5.47/README.md)
for the remaining controls. No score here measures per-event density.

## Reproduce

Use [the pinned V5.23 archive](../v5.23/README.md#reproduce) through
setting data, Python 3.12, NumPy 2, SciPy, pandas, pytest and curl.

~~~bash
work=$(mktemp -d)
python -m forecast_v548.cohort "$data" "$work/picks48.csv"
python -m forecast_v523.fetch "$work/picks48.csv" "$work/meta" "$work/idx48.csv"
python -m forecast_v523.download "$work/picks48.csv" "$work/raw" "$work/digest48.csv"
python -m forecast_v548.replay "$data" "$work" verify
python -m pytest -q forecast_v548
~~~
