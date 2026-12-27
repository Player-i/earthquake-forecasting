# V5.35 · California forecasts as issued by USGS

[Protocol and version lock](https://github.com/Player-i/earthquake-forecasting/commit/b2a52aa43581e8a59750d3619ef87875ab60b241)
· [Eligible forecasts](manifest.csv) · [Scores and controls](summary.csv) · [New Zealand and China](AGENCIES.md)

**The California sample does not establish a reliable advantage.**
On twelve January–September 2026 decisions our fixed V5.29 model gained
0.653 nats in total against the actual USGS forecasts. That is 1.056×
the geometric probability assigned to the observed category per decision.
The paired 95% interval included one. The three-class Brier score was
worse at 0.558 versus USGS 0.541 (lower is better). In the Southern
California study area the point estimate favored USGS.

| Mainshock selection | Period | Weeks | M3+ / M4+ hit weeks | Standalone / USGS (95%) | Half blend / USGS |
|---|---|---:|---:|---:|---:|
| California | Jan–Sep 2026 | 12 | 3 / 0 | 1.056 (0.862–1.289) | 1.044 |
| California | Dec 2024–Nov 2025 | 9 | 1 / 0 | 1.028 (0.921–1.143) | 1.017 |
| SCEDC rectangle | Jan–Sep 2026 | 4 | 1 / 0 | 0.912 (0.614–1.134) | 0.970 |
| SCEDC rectangle | Dec 2024–Nov 2025 | 6 | 1 / 0 | 1.034 (0.934–1.131) | 1.019 |

## What was compared

We used the [USGS Operational Aftershock Forecasts](https://earthquake.usgs.gov/data/oaf/)
as issued. Each probability applies to one seven-day window with the
original circle, depth limits and thresholds. The outcome is the
largest recorded magnitude category, below M3 (including quiet weeks),
M3 to below M4, or M4+. The [V5.29 model](../v5.29/README.md) uses
issued observations, elapsed times and the reported catalog completeness
to integrate a declining aftershock rate. It does not use USGS probabilities.
The half blend does. Neither model is the continuously updated ensemble
in V5.34. Its within-week updates would violate a fixed issue deadline.

The 21 California products were 19 Bayesian and two sequence-specific
[Reasenberg–Jones](https://earthquake.usgs.gov/data/oaf/background.php)
forecasts. We selected by issued mainshock location, preserving entire
forecast regions even across borders. Nine state cases also appear in
the SCEDC rectangle. One additional study-area case was in Mexico.
Do not add the rows together. We re-downloaded and checked all 44 files
for 22 unique releases against the V5.23 hashes. The shortest index lead
was 16.608 seconds. Release access is a historical assumption. The model
did not deliver a forecast at the deadline.

All cases had previously been studied in larger samples. The December
2025 embargo stayed closed. The historical verification catalog is
revision-prone. We kept the original V5.23 counts and coverage checks,
recomputed the probabilities directly from the files and checked the
standalone score using independent scalar arithmetic. There were no M4+
hits in either California period. The 10,000 paired group resamples use
seed 529. The joint ceiling was 2.517× in the primary sample.

## Reproduce

Follow the [V5.23 instructions](../v5.23/README.md#reproduce) through
setting the data directory outside the checkout. Use NumPy, pandas,
pyshp 3.2.0, Shapely 2 and pytest. Download the [US Census Bureau
2024 state boundaries](https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_state_500k.zip).
The loader verifies the SHA-256. From the repository root run

~~~bash
work=$(mktemp -d)
curl -fsSL https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_state_500k.zip -o "$work/states.zip"
python -m forecast_v535.select "$data" "$work/states.zip"
python -m forecast_v523.download results/v5.35/manifest.csv "$work/raw" "$work/digest.csv"
python -m forecast_v535.replay "$data" "$work"
python -m pytest -q forecast_v535
~~~
