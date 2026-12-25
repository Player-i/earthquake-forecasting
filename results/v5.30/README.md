# V5.30 · Does a half blend improve the weekly magnitude forecast?

[Protocol freeze](https://github.com/Player-i/earthquake-forecasting/commit/844776f40069b28e3a5625e41f4080ad141cd959)
· [Paired scores and ablations](summary.csv)

**The blend failed both criteria on January–September 2026.** Its joint
95% interval crossed one and its M4+ marginal log score fell below USGS.
The fixed blend averages issued USGS probabilities with V5.29. It requires
the public forecast as an input. Both panels have been studied before.

| Seven-day score vs issued USGS | Dec 2024–Nov 2025, 85 cases | Jan–Sep 2026, 67 cases |
|---|---:|---:|
| Joint gain per decision (paired 95%) | 1.262 (1.184–1.353) | 1.055 (0.985–1.134) |
| M3+ gain | 1.264 | 1.064 |
| M4+ gain | 1.032 | 0.990 |
| Joint Brier, blend / USGS | .2043 / .3714 | .3798 / .4301 |

Each issued circle and week contributes once. The joint outcome is the
largest recorded magnitude class, including quiet weeks in the lowest class.
On the later panel, 49 weeks had no M3+, 11 had M3+ but no M4+, and seven
had M4+. The blend gained 3.598 total nats on those 67 decisions. Joint
Brier sums squared errors across all three classes. Its paired difference
was −.0503 (−.0991 to −.0051), a secondary finding.

Against V5.29 alone the joint gains were 0.875 early and 1.039 later.
Against the earlier V5.23 half blend the M3+ probabilities were identical
and M4+ gained 0.993 and 1.002 respectively. Neither period justifies
selecting a new blend weight. The month of December 2025 stays excluded.

## Reproduce

Unpack the [V5.23 pinned archive](../v5.23/README.md#reproduce) outside
the repository. Use its data variable and dependencies at repository root.

~~~bash
python -m forecast_v530.joint "$data"
python -m pytest -q forecast_v530
~~~

The runner checks the committed ledger. It reuses the V5.29 paired
weekly records, checks threshold nesting and applies the frozen probability
floor. Gains exponentiate mean paired natural log differences. Intervals
use 10,000 paired resamples of overlapping region and time groups with seed
529. Every group here contains one decision. Other dependencies may remain.
This replay cannot establish delivery before historical deadlines, forecast
uncataloged events or demonstrate independent replication.
