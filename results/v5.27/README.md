# V5.27 · How much of the advantage survives a small-event ETAS control?

[Protocol freeze](https://github.com/Player-i/earthquake-forecasting/commit/844776f40069b28e3a5625e41f4080ad141cd959) · [Paired estimates](summary.csv) · [Block ledger](blocks.csv)

**The ensemble retained a 1.451× likelihood ratio per reported earthquake**
in January–November 2026 against ETAS with delayed small parents.
This is +62.95 total nats, or +0.3725 per earthquake. The new ETAS
control recovered 80.00 of the 142.96 nats separating the ensemble
from the newly calibrated M3-only arm. That is 56% of this log gap.
The two-block lower bounds for the remaining advantage exceeded one
on both historical panels. This comparison uses different controls
from the earlier 2.37× and 1.76× comparisons.

| Joint space-time comparison | Jan–Nov 2026, 169 reports | 2020–25, 1,050 reports |
|---|---:|---:|
| Ensemble / delayed ETAS | 1.451 (1.271–1.831) | 1.690 (1.580–1.811) |
| Ensemble / recalibrated M3 ETAS | 2.330 (1.814–3.440) | 2.362 (2.170–2.617) |
| Delayed / recalibrated M3 ETAS | 1.605 (1.386–1.922) | 1.397 (1.270–1.562) |

## Interpretation

Both arms have access to the same revised Southern California M2+
history with a simulated day of delay below raw M2.95. Earlier M3
parents enter immediately. Representation differs. ETAS uses rounded
M3 marks and raw smaller marks. Some learner features use finer M3
precision after a short guard. This is a restricted, calibrated ETAS
alternative, with fixed V5.2 regional kernel shapes. No exhaustive refit
of every kernel parameter or external replication was performed.

Only M3+ targets contribute log rewards. Each arm pays its entire
regional integral, including quiet periods. Days, km² and 0.001°
clipped report cells follow the earlier experiment. The delayed kernel
enters after one day plus a microsecond with the original age preserved.
Calibration uses 2,063 targets in 2014–19, following pre-2014 fitting.
The late delayed ETAS integral was 181.42 versus 181.86 for the M3 arm.
Doubling the quadrature order changed the late delayed score by
0.00011 nats. The unscaled regional check agrees with every archived
reward and charge within 0.000001. An independent EM solution and
direct kernel and time-integral checks reproduced the gain.

The intervals resample pairs of neighboring blocks. Six-block results
are in the ledger. The late sample has just 12 blocks including a short
remainder, so these are sensitivity estimates. They condition on the
archived ensemble's four-stream numerical integration and cannot cover
catalog revisions, model selection or missing reports. Both panels have
been examined. Results describe continuously updated likelihood, separate
from actual issued USGS aftershock probabilities.

## Reproduce

Use Python with NumPy, pandas, scipy, shapely, geopandas, pyproj and
etas 4.1.0, plus GCC with OpenMP. Run from the repository root.

~~~bash
tmp=$(mktemp -d)
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
python -m forecast_v527.catalog "$tmp"
python -m forecast_v527.run "$tmp/events.csv"
python -m pytest -q forecast_v527
~~~

The catalog builder retrieves eight pinned public files. It reproduced
the private micro input after the M2 cutoff byte for byte. The runner
checks the existing ledgers by default. [Reference](../../forecast_v527/reference.csv)
joins the nontraining block summaries in the December 12 research copy
of ten/pool/baseline.csv (SHA256
8b0c0b4408a69c35d638a8dc7545b3859d605c298e9b063acdffacfdc9643263)
to the frozen quorum_lag column in ten/audit/blocks.csv on start, end
and events. This independently rebuilds ETAS and compares archived
ensemble scores. The ensemble itself was not retrained or rescored.
The fitted-count area comes from [EarthquakeNPP](https://github.com/ss15859/EarthquakeNPP/blob/26d18048e1ca8ff2b02c7016b993de48ed0760f5/Experiments/ETAS/output_data_SCEDC_30/parameters_0.json).
