# V5.105 — blocked original source geometry plus monthly target availability

**No score.** The fixed derived GEAR1 comparison and November 2024 global-complement interval were preregistered before interpreting source bytes. The authenticated V5.104 source replay stopped at `native depth support differs` (the preregistered 0–70 km depth was based on original GEAR1 publications; it cannot simply be assumed for the downsampled demonstration artifact). No calibration counts or derived candidate forecasts were computed. No target values fetched, read, or scored.

The exact official final GCMT November 2024 file HEAD also returned HTTP 503; the committed metadata-only `target-head.json` records the blocker, no status-200 download pin. The fixed target acquisition gate refuses to proceed. Do not substitute a different panel or reinterpret depth as missing/no events. Preserve the prior mask and all results.

- Frozen protocol + strict generic NDK parser `110c74026516466c832f95828edae79aa7bac660`.
- Geometry/calibration code, independent arithmetic verifier, acquisition code, synthetic tests and target metadata receipt `e75a1aaa36eae4a2e2060f425cfd624e60818488`.
- 31 synthetic focused V5.104–105 unittest cases pass, including 10 NDK, 5 source acquisition, 4 grid/calibration, 5 target receipt and 7 independent score tests. No empirical comparison performed.
- Reproduction (source bytes external): `python -m forecast_v5105.prepare /tmp/v5104-source-cache results/v5.104/acquisition.json /tmp/v5105-forecast.json`. Expected block at depth contract. HEAD availability may change; target payload and score remain barred.
- New restricted source-only successor: diagnose aggregate geometry/units and seek independently documented compatibility of derived depth convention; a narrow correction must be frozen separately before calibration. No change to candidate, prior period, target support contract without explicit source documentation or further panel selection.
