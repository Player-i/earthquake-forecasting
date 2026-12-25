# V5.91 — Original CSEP daily ETAS scalar transfer: small inconclusive gain, fails gates

[Protocol lock](https://github.com/Player-i/earthquake-forecasting/commit/78c8cb3491be90c2161b5d389f0e4cab9a75be0d), [access ledger lock](https://github.com/Player-i/earthquake-forecasting/commit/43bdda89b6d18c44b6fc7e14194a965c36e42cb5), [aggregate score](score.json). V5.89 blocked before targets; V5.90 independently found the 10.0 terminal-bin numeric sentinel and source-documented open M8.95+ bin, permitting the narrow preregistered V5.91 geometry fix only. No coefficient/model/date reselection.

**Primary geometric likelihood gain per report: 1.02331× (descriptive paired 95% interval 0.98751–1.29223×). Both advancement and 1.30 diagnostic gates fail.**

| Matched original daily CSEP comparison | Original ETAS_DROneDayMd2.95 | Unchanged fixed 0.95 count scaling |
|---|---:|---:|
| Available original Q1 2017 24h dates | 85 | 85 |
| M≥3.95 reports (all matched bins) | 4 | 4 |
| Expected count | 5.947130 | 5.649774 |
| Integrated count log likelihood (nats) | -17.513919 | -17.421735 |
| Joint binned space–magnitude–day log likelihood (nats) | -48.875992 | -48.783808 |

Both count and joint differences equal +0.09218334 nats; geometric per-day gain 1.001085× (0.998981–1.003150×). Quiet days (81) contribute +0.286259 nats, active days (4) contribute −0.194075 nats: gain is quiet-day driven, not an improvement on active forecast windows. Spatial/magnitude conditional gain zero by construction. Identity ablation Δ=0. Leave-one-calendar-week-out per-report gain 1.01572–1.04313×. The outcome-free ceiling if at least one report is observed was only 1.27898× for this fixed scalar; per-day ceiling 1.003504×. Frozen 10,000 paired seven-calendar-day draws had 93 zero-report draws omitted only from the per-report interval, zero zero-day draws. Only four reports, 13 temporal blocks and clustered event counts limit inference. No post-assessment calibration or search.

All 85 original available days passed exact 7682×51 active cell/bin verification (native 0.1° grid, 0–30 km, ordinary 0.1 M bins and documented open terminal sentinel), nonnegative finite rate/flag checks, and canonical lattice geometry. The original source HDF5 digest, V5.85/V5.88/V5.90 ledger digests, all five source/target byte hashes and exact original/viewer event identity, time and assigned-bin membership across all 90 calendar days were verified. No target in native open support contradicted the finite viewer membership, no midnight-clock ambiguity, and all scored observed bins had positive rate. No viewer forecast totals, annual unit scaling, density conversion, weights, or raw catalog committed. Original full member is the named CSEP forecast, not presumed equivalent to the derivative ETAS_DR key. Acquisition locked before either catalog parsed. Source documentation establishes prospective research operation and integrated daily expected counts, not individual immutable issue timestamps; archived final verification catalog is not as-of historical input. No causal adaptive correction or full learned-ensemble test.

This is an original independently operated prospective forecast *archive transfer* with overlap of our own earlier development years, not a new blind temporal holdout, government warning comparison, continuous point-process likelihood, or worldwide superiority. Fixed correction failed independent Italy (V5.80) and fails this gate too. Preserve both; stop selecting on examined panels. Next criterion is a genuinely new mature panel with causal issuance vintages, or independent external prospective evidence with authenticated original releases. V5.43/V5.25/V5.66 embargoes remain unchanged.

Seven synthetic primary tests passed under NumPy/h5py. Reproduce only from the exact external verified original HDF5 and hashed source/target bytes, after the committed access ledger, using the frozen commands in [PROTOCOL.md](../../forecast_v591/PROTOCOL.md). No raw rates or individual target details committed.

Partial scratch regression: 419 passed, 10 skipped, 15 subtests using pytest `--import-mode=importlib --ignore=forecast_v527 --ignore=forecast_v533 --ignore=forecast_v534` (the local scratch does not contain forecast_v4). Prior V5.88 partial suite had 438 passed, 5 skipped. Ordinary pytest scratch collection failed on duplicate module names/missing forecast_v4, so neither run is claimed as complete Git branch CI.

Independent offline verifier (`forecast_v591/verify.py`, frozen with the primary code) exited 0: all committed access digests and exact mask/target membership, original-grid integrated count and joint log-score fields, paired 10,000-draw intervals, active/quiet decomposition, ablations and all aggregate score fields reproduced. No additional network requests or target details emitted.
