# V5.82 — Source-chain audit passes conditionally; artifact provenance still blocked

[Locked URL-only repair](https://github.com/Player-i/earthquake-forecasting/commit/e5579d86c00ce4017dc2837084282cc403da0f2e) · [Source access, exact source checks and synthetic results](source_audit.json) · [Preserved V5.78 failed access](../v5.78/README.md)

Both corrected exporter URLs returned HTTP 200 and matched their
original SHA-256 pins. The previous 23 successful objects were copied
into a separate external cache only after verifying their frozen
V5.78 sizes and digests. All 25 source/metadata objects therefore passed;
the V5.78 source-stage failure is resolved without changing any
analytical semantics or reading any catalog, forecast, or target.

The pinned public configuration specifies ETAS_DR as a time-dependent
gridded forecast, `forecast_unit: 1`, floatCSEP v0.6.1 and pyCSEP
v0.8.2. Exact source statements confirm the conditional chain in both
floatCSEP v0.6.1 and v0.6.2:

1. The model config is propagated to the gridded forecast repository.
2. The loader uses the window duration in decimal years divided by
   the configured forecast unit; unit=None is identity.
3. The pyCSEP scale setter and data accessor apply this multiplier.
4. The dashboard exporter reads forecast data and computes cumulative
   totals (rounded to four decimals) before display-data quantization.
   It also replaces non-finite rates with zero. Forecast conformance
   and source converter decimal formatting are additional concerns.

The two source-extracted arithmetic expressions are verified against
exact locally approved ASTs and executed with **synthetic** midnight
times only, not downloaded library code, true forecasts or catalogs.
In all 90 calendar days, both releases give the same conditional
factor range [0.002739726027357392, 0.0027397260275847657],
with maximum absolute discrepancy 1.8751e−13 from 1/365 and
identity for unit=None. The earlier toy rounding and sign-flip
calculations are reproduced.

**Important limitation:** matching source paths and the early/source
models.yml Git blob do not authenticate actual artifact-generation
settings. The derived commit contains neither models.yml nor config.yml
in california-td, the original HDF5 rates were not acquired here, and
the realized runtime and original-data-to-derived-artifact link remain
unverified. Do not use the derived totals as original daily integrals
or correct them by 365 on this evidence alone. No actual assessment
score or model multiplier is calculated.

**Tests:** 22 synthetic tests passed. Offline replay exactly matched
the aggregate result and ledger except the HTTP transport status fields,
which are absent in cache-only mode. No source bytes, raw metadata,
catalogs, or local caches are committed.

**Next:** use an original archive forecast or an independently
authenticated equivalent under a new frozen protocol; require actual
unit and source provenance before assessing a matched candidate.
