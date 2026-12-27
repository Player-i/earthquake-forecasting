# V5.9 · What carried into 2020–2025?

**The rate reduction transferred. The spatial and pooling additions did
not improve on it.** We applied V5.8 unchanged to six later years of the
Southern California catalog. All three thresholds improved over V5.4,
including the paired 30- and 180-day uncertainty checks. Scaling V5.4
alone by 0.95 produced slightly higher point scores at every threshold.

| Threshold | Reports | V5.8 / V5.4 | 0.95 × V5.4 / V5.4 | V5.8 / scaled V5.4 | V5.8 / adaptive ETAS |
|---|---:|---:|---:|---:|---:|
| M2.0 | 8,051 | 1.007842 | 1.008186 | 0.999659 | 1.518210 |
| M2.5 | 3,074 | 1.012034 | 1.013339 | 0.998712 | 1.504048 |
| M3.0 | 1,050 | 1.013207 | 1.013212 | 0.999995 | 1.373059 |

The last two columns answer different questions. The first isolates
the additional effect of adaptive pooling and angular structure after
both forecasts receive the same overall scale. Only M2.5 had intervals
entirely below a tie at both block lengths. The final column compares
the complete forecast with the adaptive ETAS baseline in these later
years. V5.4 itself reached 1.5064× on M2.0 in this period. Changes in
absolute gains between periods cannot be credited to model changes.

The [protocol](../../forecast_v59/PROTOCOL.md) froze the evaluation before
scoring. These are overlapping later windows in one region. The annual
revisions select local earthquakes, while the older EarthquakeNPP inputs
also contained other event types. Prior release studies examined portions
of these years. The histories assume revised reports are available at
origin time. This result is retrospective.

The historical fits used data before 2014. All 2014–2019 reports were
retained as history. Reapplying the refitted component models to the
original three SCEDC assessment panels reproduced the original multipliers
exactly. The later count mismatch motivated a new update that learns
from completed 30-day periods.

See the [paired scores and intervals](benchmark/summary.csv), [estimated
counts](benchmark/diagnostics.csv), [fitting and input records](benchmark/manifest.json)
and [reproduction instructions](REPRODUCE.md).
