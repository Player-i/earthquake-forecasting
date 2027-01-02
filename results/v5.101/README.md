# V5.101 — calibration passed, assessment identity gate failed

**No scored result.** This version kept V5.100's candidate, exposure and exact native reporting convention unchanged, restricted the report population to explicitly classified earthquakes, and predeclared the missing-type count sensitivity before reopening calibration.

- Authenticated source bytes and replayed the exact native 6,344-cell/260,104-bin mask and normalized map fingerprints. 126 confirmed eligible preferred reports during 2014–21, all eight years supported, fixed 123-day expected count 5.3039014374 in every arm.
- Of 79,610 unknown/missing-type source rows in calibration years, every one was physically ineligible under the exact native reporting contract. No unresolved-year, unresolved-geometry, unknown-in-support or extra sensitivity rows. Therefore this strict report-population definition does not discard any physically eligible unknown-type rows **in this snapshot**. This is not proof of catalog completeness or robustness to classification drift/missing earthquakes.
- Frozen protocol `c08619b4fc5a4ddbdaca62538485dbd0c2b7a6da`; implementation `9fc639218a936ed7949f4173720cea50dac14831`; pre-target forecast fingerprint `a6811936144eee8289204a38f3d81013fc8abb76`; target hash-only receipt `9b67605f02b58065caec729859810cb3f4f4e4bb`.
- Both GeoNet endpoint requests returned HTTP 200 and receipts were committed. The WFS CSV was 282 bytes; FDSN preferred QuakeML was 6,505,316 bytes. Parsing stopped at exact event ID/day/native-bin membership mismatch. No candidate or baseline likelihood, comparative ratio, paired interval, or model advancement inference computed. Do not score on their intersection or treat a source mismatch as earthquake absence. The aggregate gate failure is preserved in `score.json`.
- 20 new/inherited V5.100–101 unit tests passed; 44 focused V5.96–101 regression tests passed. Independent review confirmed the calibration and sensitivity implementation; independent score verifier was not reached on observed inputs.

Reproduction (external cache, previously frozen public source hashes; avoid refetching new target bytes under the existing receipt):
```sh
python -m forecast_v5100.acquire /tmp/v5100-source-cache /tmp/v5100-acquisition.json
python -m forecast_v5101.run prepare /tmp/v5100-source-cache results/v5.100/acquisition.json /tmp/v5101-forecast.json
# V5.101 original target bytes must match results/v5.101/targets.json.
python -m forecast_v5100.targets /tmp/v5100-source-cache results/v5.100/acquisition.json results/v5.101/forecast.json /tmp/v5101-targets.json
python -m forecast_v5101.run score /tmp/v5100-source-cache results/v5.100/acquisition.json /tmp/v5101-score.json --forecast-ledger results/v5.101/forecast.json --target-ledger results/v5.101/targets.json
```
Do not mistake a refetch for archived identical bytes: verify exact receipts; if revision changes contents stop. Future work: independent metadata/schema/query diagnostic, not a model adjustment, followed by genuinely new historical-release/region tests if sources cannot be matched.
