# V5.79 — Original CSEP source acquisition

- Frozen protocol: `e57986f7cd69d1051d99b367b4a5f9eef2486fdb`.
- Selected original model identity: `ETAS_DROneDayMd2.95_1day.hdf5`; no claim that this is the derivative dashboard label `ETAS_DR`.
- Scientific objective: authenticate a named original archive member, not score a forecast. No earthquake outcomes, target catalog, rate array, matched-baseline score, likelihood gain, or SOTA claim is permitted in this run.
- Dataset's official Zenodo publication: <https://doi.org/10.5281/zenodo.15076187>. The data paper (DOI <https://doi.org/10.1038/s41597-025-05766-3>) documents each grid-cell forecast rate as a count over the next 24 hours. Archive member identity and values still require independent validation before assessing forecasts; the V5.78 derivative unit mismatch remains unresolved for that dashboard.
- Public range probe before protocol freeze: HEAD 200, ZIP size 56,449,171,382, ETag `"md5:a29fba14b7b2ad3f8f7900ca5e5255d2"`; HTTP 206 for 65,536-byte ZIP64 tail and 102-byte local header. Exact metadata and hashes frozen in code. Selective 939,066,478-byte compressed member extraction avoids the full archive. No forecast values accessed in the metadata probe.
- Tests: 12 synthetic tests passed (`python -m pytest -q --import-mode=importlib forecast_v579/test_acquire.py`, pytest 9.2.0 from separately installed test environment). Expected DEFLATE/raw hashes, ZIP64 bounds, CRC/size checks, strict HTTP ranges, byte cap and corruption refusals tested; no source data in tests. `python -m py_compile forecast_v579/acquire.py` passed.
- Reproduction (after reviewing protocol; use an existing external directory, never a repo path):

```sh
python -m forecast_v579.acquire --metadata-only
python -m forecast_v579.acquire --output /external/cache/ETAS_DROneDayMd2.95_1day.hdf5
```

The precommitted run enforces a 360-second hard deadline and 1 GB body limit, streams only the exact member, validates archive identity before/after and cleans incomplete output. Aggregate run metadata is in `acquisition.json`; the HDF5 bytes are never committed. Next experiment conditional on retrieval: independently validate original schema/coverage, then commit separate matched causal assessment protocol before reading any rates/outcomes. If blocked, retain the source checkpoint and prioritize authentic partial range acquisition without selecting on forecast performance.

**Observed result: blocked before payload.** The precommitted program completed HEAD validation, then timed out at `central_directory` (second HTTP request; 27.227 seconds; zero response-body bytes counted). No retry or payload request was made. No authenticated HDF5 file exists and no baseline score or forecast gain can be reported. Earlier successful 206 metadata probes used literal suffix `bytes=-65536` and/or a separate transport request; this attempt used an exact positive tail range. Any transport change must be precommitted as a successor, not silently alter this failed version.
