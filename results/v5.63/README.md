# V5.63 · Five quiet months favor lower probabilities

[Protocol and issue lock](https://github.com/Player-i/earthquake-forecasting/commit/ccddc8fbd83931cf98df7928e4d88a6cea2b445f) · [Full scores](summary.csv)

**Failed the prespecified gate.** The history-capped mixture gained
1.3582× over issued USGS Reasenberg–Jones forecasts (paired 95%
0.9928–2.3421) but lost against the simpler V5.29 declining rate on
every decision. That comparison gave 0.9815× (0.9808–0.9824).
V5.29 itself scored 1.3838× against USGS as a secondary comparison.

These are geometric likelihood ratios per 30-day maximum-magnitude
class decision. All five windows stayed below M3. The entire +1.5309
nats against USGS came from quiet windows. Mean log scores were
−0.2263 versus −0.5325. The adjusted lower endpoint was 0.9826×.
Dropping one mainshock at a time gave 1.0397–1.4753×. No evidence
about performance during active windows or M4 events can be extracted.
The simpler model assigned more probability to the realized quiet
category than the mixture. Forcing persistence did worse than the
mixture (candidate / forced 1.0203×). Thresholding inclusion reproduced
the declining model on this panel.

All five original forecast pairs passed a 300 s public index lead
(minimum 523.745 s), probability and count checks. The issue ages were
25–49 days. No model fitting used these five decisions. All mainshocks
appeared in V5.31. Four also had later products used in prior work,
so some target activity could have entered those histories. This
historical replay is exploratory. It tests a duration-adjusted V5.41
mixture, equivalent to capping V5.47 exposure at the released history.
It does not retest the full learned ensemble.

## Replay

From the repository root, follow the [V5.23 archive setup](../v5.23/README.md)
to set `data` to the verified files/data directory. Use Python 3.12,
NumPy, SciPy, pandas, pytest and curl. Keep caches outside Git.

~~~bash
work63=$(mktemp -d)
python -m forecast_v563.cohort "$data" "$work63/screen.csv"
cmp "$work63/screen.csv" results/v5.63/screen.csv
python -m forecast_v523.fetch "$work63/screen.csv" "$work63/meta" "$work63/idx63.csv"
python -m forecast_v523.download "$work63/screen.csv" "$work63/raw" "$work63/digest.csv"
python -m forecast_v563.study "$data" "$work63" verify
OAF_ARCHIVE="$data" python -m pytest -q --import-mode=importlib forecast_v563
~~~

The [next test](../v5.64/README.md) was frozen before either score
was opened. It includes a separate numerical verifier for both runs.
