# V5.85 — Original CSEP source member fully authenticated (no assessment)

**Result: full source acquisition passed.** The transport-only protocol,
code and synthetic tests were locked in
[cddf514](https://github.com/Player-i/earthquake-forecasting/commit/cddf514ac6502ba74c1245b664d907ce2e797401)
before acquisition. All 112 exact nonoverlapping chunks completed without
retry or failed batch; post-transfer pinned HEAD was confirmed. The pinned
archive HEAD, ZIP64 tail/central directory, selected local header, exact
range/status/header/length checks, complete DEFLATE stream, ZIP CRC and both
hashes were verified. The named original member is
`hdf5_files/ETAS_DROneDayMd2.95_1day.hdf5` from the
[official Zenodo source](https://zenodo.org/records/15076187/files/Next_day_CSEP_database.zip).

| Source integrity metric | Verified result |
|---|---|
| Compressed member bytes | 939,066,478 |
| Raw member bytes | 975,242,565 |
| Compressed SHA256 | `387598433dcbd2d8be694da0e9b0df7e20dec17c0b02641169ef047e4ccb7184` |
| Raw SHA256 | `b5bb4ba8a0abb8919be21ddeb0dbc9acb70ed33c03302ddb0b9c084a093e07fd` |
| Raw CRC32 | `05a9b223` |
| Acquisition time | 299.236 seconds |
| HTTP requests | 117 |
| Body bytes | 939,132,116 |
| Chunk checkpoint | 112/112, no resume needed |

An independent byte-only check then rehashed every cached compressed chunk,
the concatenated stream and the decompressed member; raw CRC and both lengths
also matched. No HDF5 parser was invoked. All 4 new synthetic tests passed;
the combined V5.79/V5.81/V5.85 transport regression passed 26 tests.

The external cache remains at `/tmp/csep-v585-cache` and may not persist on
future runs. No raw bytes, cache, or catalog are in Git. The complete per-chunk
hash/interval ledger is `acquisition.json`. Reproduce with
`python -m forecast_v585.acquire` in a clean external-cache environment as
specified by the protocol. A complete cache must not be overwritten.

This establishes archival byte integrity, not proof of original release time,
the forecast's physical units, an equivalence to dashboard ETAS_DR, or an
operational skill improvement. No forecast values, target labels, or scores
were accessed. The next separately frozen source audit must examine schema,
time/cell coverage, units and historical provenance, then freeze a matched
causal assessment before any target access. Do not promote any model on this
result. Prior ledgers are unchanged.
