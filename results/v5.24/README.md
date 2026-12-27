# V5.24 · Direct autumn USGS replay did not establish an advantage

[Protocol](https://github.com/Player-i/earthquake-forecasting/commit/5a4c0dfafe8cd67d2dced70678f58608d5a444a5)
· [Version lock](manifest.csv) · [Scores and ablations](summary.csv)

The same [V5.23](../v5.23/README.md) model scored 1.021× the probability
of the observed outcomes per M3+ forecast (paired 95% range 0.712–1.354).
This falls short of the superiority rule. Only one of 12 sequences had
a recorded M3+ earthquake in the forecast window. The forecast counts
of **windows with a hit** were 1.06 for the challenger and 2.65 for USGS.
Brier scores were .0870 and .1131 respectively. Deleting one group at
a time yielded 0.943–1.191×. The same 12 windows gave 0.872× at M4+
(0.609–1.063). The empirical M3+ ceiling was 1.422× even with perfect
knowledge of outcomes.

| Model versus issued USGS | M3+ | M4+ |
|---|---:|---:|
| Frozen declining-rate count model | 1.021 | 0.872 |
| Prior without sequence counts | 1.056 | 0.931 |
| Constant rate | 0.841 | 0.968 |
| Equal probability blend with USGS | 1.050 | 0.970 |

## Data and interpretation

The registration preceded the V5.23 scores. On December 17, 2026,
[ComCat](https://doi.org/10.5066/F7MS3QZH) returned 21 events for
the date screen. Two (us6000u18k and us6000u4q4) had no matching
48-hour product. Four of 19 matched versions were outside the start
dates. Three more were indexed too late. No substitutes were used.
The first retained window started October 1, the last November 10 UTC.
All 12 used separate event IDs from V5.23 and preceded their windows
by at least nine minutes on the index clock. USGS product hashes and
nominal 48-hour observations passed. Outcomes came from fresh USGS
queries at least 28 days after window end. The scalar implementation
checked both primary gains. This is an internal historical replay with
new sequences. It does not establish independent external replication,
real-time performance, or skill for undetected earthquakes.

## Reproduce

Credit to the U.S. Geological Survey for the
[issued OAF products](https://earthquake.usgs.gov/data/oaf/) and
[ComCat service](https://earthquake.usgs.gov/fdsnws/event/1/).
The source responses contain generated timestamps and the catalog can
change. No raw files are committed. From the repository root run

~~~bash
tmp=$(mktemp -d)
python -m forecast_v524.select "$tmp"
python -m forecast_v524.report "$tmp" --refresh
python -m pytest -q forecast_v523 forecast_v524
~~~

The refresh checks selected releases and aggregate scores against the
originals, allowing only the raw outcome response hashes to change.
It cannot certify unchanged event details. For exact byte-level replay
with the original local cache omit --refresh. The initial discovery
response SHA-256 was
56cd73b69568be87cd5e521ed91a1a20a4eb593736c624125df2dac42af6fd79.
