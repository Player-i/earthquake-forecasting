# V5.76 · External CSEP archive: unit provenance failed before scoring

[Locked protocol](https://github.com/Player-i/earthquake-forecasting/commit/c109720be4a11618cea3af294ad3f2de14166c5e) · [Partial access/digest ledger](access.json)

This is a useful new comparator: the independent CSEP testing center's
archive contains actual prospective 24-hour California forecasts.
The original HDF5 model file and full archive were unavailable from
this environment (Globus HTTP 503, Zenodo HTTP 403). The official
preliminary dashboard derivative exposes cumulative forecast totals
before display quantization, with 85 of 90 ETAS_DR daily headers
available. The fixed challenger is the V5.8-style 0.95 scalar, not
the full learned ensemble; its development dates overlapped 2017.

**No empirical likelihood score was calculated.** Independent pre-score
source review identified a potentially material unit problem. The
converter writes the original daily HDF5 rates unchanged except for
decimal formatting. The dashboard model configuration uses
`forecast_unit: 1` (time-dependent gridded model), and the exporter
uses `model.get_forecast`, which can rescale rates by the forecast
window duration in decimal years divided by forecast_unit. A daily
forecast in 2017 could therefore be multiplied by 1/365 before the
display totals are calculated, despite the source archive documenting
24-hour expected counts. The original HDF5 bytes and per-forecast
deadlines cannot be authenticated here. Do not assume the viewer
totals are original daily integrated intensities or invert the unit
factor without a separately frozen provenance check.

Acquisition was interrupted when this concern arose. Queued threads
drained and the original CSEP catalog download raced the stop;
its bytes were hashed only, not parsed or assessed. Final access
ledger: 92 forecast/source metadata files plus one unparsed original
catalog; viewer catalog retrieval interrupted. No target count,
likelihood calculation, model fitting, or candidate selection occurred.
No raw catalog, source file, forecast header, or cache is committed.

Five synthetic tests passed, including rate-rounding bounds and
paired score calculations; independent synthetic formula/bootstrap
review agreed. This is an availability/units failure, not evidence
of worse or better model skill. Next step: authenticate actual model
identity and rate units from the original archive or a verified
conversion path before using the 2017 reference. Keep V5.43 and
other prospective reservations sealed under their prior protocols.
