# V5.23 · First head-to-head replay against issued USGS forecasts

[Protocol](https://github.com/Player-i/earthquake-forecasting/commit/f6f251114ed52559ee56fa91d49565d396160c30)
· [Version lock](manifest.csv) · [Full results](summary.csv)

The fixed count model gained 3.84% in geometric probability per M3+
decision over 67 USGS forecasts in January–September 2026. The paired
interval crosses parity. It lost on M4+. **The superiority criterion
failed.** An earlier panel's larger gain did not carry over reliably.

| Recorded earthquake within seven days | Cases with a hit | Model / USGS expected hits | Gain (paired 95%) | Brier, model / USGS |
|---|---:|---:|---:|---:|
| M3+, Dec 2024–Nov 2025 | 8/85 | 15.05 / 34.91 | 1.449 (1.292–1.619) | .0614 / .2120 |
| M3+, Jan–Sep 2026 | 18/67 | 14.16 / 25.31 | 1.038 (0.899–1.198) | .1628 / .1877 |
| M4+, Dec 2024–Nov 2025 | 3/85 | 5.69 / 10.78 | 1.074 (1.050–1.100) | .0117 / .0234 |
| M4+, Jan–Sep 2026 | 7/67 | 4.49 / 8.06 | 0.882 (0.733–1.026) | .0840 / .0734 |

A hit means one or more cataloged earthquakes in that forecast's own
week and region. The primary log advantage was 2.5255 nats in total,
0.03769 per decision. The Brier error fell by 13.3% but its paired
difference interval was −0.0739 to +0.0251. A perfect forecast has
log score zero. Since the issued baseline averaged −0.56232 nats,
**even perfect predictions could gain at most 1.755×** on this panel.
A 50× gain would require 3.912 nats per decision. Exponentiating
a sum over unrelated forecasts does not measure per-decision skill.

## What the comparison covers

The challenger integrates a decaying aftershock rate and updates its
productivity using only the same published input counts and exposure.
It uses no learned weights or fit to either panel. This is separate
from the continuously updating 2.37× experiment. USGS issued
Reasenberg–Jones forecasts for these cases (63 Bayesian and four
sequence-specific on the primary panel). No ETAS superiority follows.

Verified 162 issue versions, both official files per version and SHA-256
from ComCat, original counts, regions and chronology. Ten December
2025 cases were reserved and omitted. All products were indexed before
their windows, sometimes by only 16.608 seconds. This is a historical
replay with the same available observations. It does not establish
real-time delivery at that speed. The November ComCat recount agreed
on all 324 bins. A separate implementation reproduced the four primary
and secondary panel estimates using a third-party extraction of the
same records. No external team has validated the challenger.

Without history the 2026 M3+ gain fell to 0.919×. With constant rate
it was 0.845×. The prespecified 50/50 blend gave 1.064× (0.996–1.138).
At reported completeness above M3 the primary gain was 1.053× on 51
cases, compared with 0.992× on the other 16. These are diagnostics.
Missing events could make fewer predicted recordings look better
without improving forecasts of physical hazard. Earlier archive-wide
analysis was public before this study. Regions can share seismicity
even when target circles do not overlap in time and space.

## Reproduce

Credit to the U.S. Geological Survey, [ComCat](https://doi.org/10.5066/F7MS3QZH),
[OAF](https://earthquake.usgs.gov/data/oaf/) and the
[public extraction and prior analysis](https://sciscape.io/p/06f1084f1a744733582e3a63a15947e064177f533a4b86e4f26b2d410d2df3b2).
Use the repository root, Python 3.12, NumPy, pandas, pytest and curl.
Keep raw downloads outside the repository. The independent command
checks results using only the frozen archive. The remaining commands
also require historical USGS versions to remain available.

~~~bash
tmp=$(mktemp -d)
id=06f1084f1a744733582e3a63a15947e064177f533a4b86e4f26b2d410d2df3b2
curl -fsSL "https://github.com/azaho/sci-archive1/releases/download/sci-06/$id.zip" -o "$tmp/source.zip"
echo "170c92454e69f5cfe0d9707a935bc96386e48e608b9cd77e75567660354c1d16  $tmp/source.zip" | sha256sum -c -
unzip -q "$tmp/source.zip" 'files/data/*' -d "$tmp"
data="$tmp/files/data"
python -m forecast_v523.independent "$data"
python -m forecast_v523.cohort "$data" "$tmp/cohort.csv"
python -m forecast_v523.fetch "$tmp/cohort.csv" "$tmp/meta" "$tmp/index.csv"
python -m forecast_v523.download "$tmp/cohort.csv" "$tmp/raw" "$tmp/products.csv"
python -m forecast_v523.replay verify "$data" "$tmp/index.csv" "$tmp/raw"
python -m pytest -q forecast_v523
~~~
