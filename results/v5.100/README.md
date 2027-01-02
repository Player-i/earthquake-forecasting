# V5.100 — blocked before assessment

**Outcome: no score.** All four pre-assessment source artifacts authenticated exactly. The native geometry gate and rate-support checks preceded the preferred calibration reader; that reader stopped at the predeclared fail-closed condition `missing/unknown calibration event type`. No assessment target requests, interpretation, metric calculation or model selection occurred. No improvement ratio, independent replication, or operational claim follows from this version.

- V5.99 diagnosed non-equivalence of moment-tensor Mw/centroid depth and preferred-report marks. V5.100 switched only the calibration source, not the fixed 50/50 mixture, native mask or July–October 2026 assessment.
- Source receipt: `acquisition.json`; frozen protocol and source acquisition commit `ab4111c6adb8fece8768e969820d8c9245b21736`; scorer, independent verifier and source ledger commit `e07e0349a62ca69d497389cbe828682b6b0a7a1e` (before source interpretation).
- Independent verifier crosschecks Decimal conditional-allocation-plus-count score against the V5.96 full daily scoring arithmetic; no observed inputs reached it. 14 synthetic unittest cases passed.
- Main consolidation PR #10 had already merged research through V5.99. This version is on successor draft PR #11; no prior ledgers overwritten and no changes to main.
- Prior last empirical result V5.91: 1.02331× versus the stated CSEP ETAS 0.95 scalar baseline, four reports, failed advancement gate. It is not a NZ result or evidence of 1.30×.

Reproduce with external cache only:
```sh
python -m forecast_v5100.acquire /tmp/v5100-source-cache /tmp/v5100-acquisition.json
# compare acquired byte hashes and freeze the receipt
python -m forecast_v5100.run prepare /tmp/v5100-source-cache results/v5.100/acquisition.json /tmp/v5100-forecast.json
python -m unittest forecast_v5100.test_prepare forecast_v5100.test_acquire forecast_v5100.test_verify -q
```
Expected exit 1 at calibration type gate. Raw source data and all rate arrays remain outside Git. Next: separately preregister explicitly classified earthquake report cohort, its excluded/missing type audit and common-rate sensitivity without reading assessment outcomes; retain the V5.100 failure and never infer that missing classification means an earthquake.
