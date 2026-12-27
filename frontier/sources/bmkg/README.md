# Indonesia • BMKG RepoGempa v2

The Indonesian Agency for Meteorology, Climatology and Geophysics (BMKG) publishes the
[preliminary earthquake catalogue](https://repogempa.bmkg.go.id/eventcatalog).
The source used here is Agapitus Keyka Vigiliant, *Earthquakes in Indonesia*, v2,
Kaggle, [DOI 10.34740/kaggle/ds/1934565](https://doi.org/10.34740/kaggle/ds/1934565).
The [maintainer's archive](https://github.com/kekavigi/repo-gempa/tree/539ed6e461c409da1475781fd57bbc6deaef66ef)
and parser are pinned at commit `539ed6e461c409da1475781fd57bbc6deaef66ef`.
[Manifest dated 2026-08-16](https://github.com/kekavigi/repo-gempa/blob/539ed6e461c409da1475781fd57bbc6deaef66ef/MANIFEST.md).
The archive contains preliminary records as subsequently revised. The maintainer licenses the
compilation under CC BY 4.0 and parser under MIT. BMKG retains rights to underlying content.

## Reproduce

Run in this directory. The local environment used Python 3.13.5, pandas 3.0.5, and pyarrow 22.0.0.

```sh
source /workspace/quake-work/activate
uv pip install --python "$(which python)" --target .deps zstandard==0.25.0 selectolax==0.4.6
python acquire.py
```

The script verifies SHA-256 for the source archive, upstream parser, and reconstructed
TSV, using the manifest checksums for the archive and TSV. The upstream parser keeps the
last fetched revision of each event ID and discards incomplete stubs with no parseable
origin time. It does not query BMKG during extraction. The acquisition script reads
the published event coordinates, depth in km, and original `magnitude` without conversion
or rounding. It keeps records with magnitude ≥ 2.95 and depth in [−5, 700] km. The event
ID gets a `bmkg:` prefix. Times are UTC Unix milliseconds truncated from the source.
Both files use columns `id, t, lat, lon, depth, mag`, sorted by time then ID.

Training starts with the first available date, 2008-11-01, and runs through 2016.
The holdout covers 2017 through 2025 inclusive. The archive ends in August 2026, so
the partial 2026 calendar year is omitted. No geographic or agency filters were applied.
This network catalogue includes events beyond Indonesia and mixes magnitude scales.
It does not establish uniform detection completeness. The archive flags 143 calendar
days as broken through 2025. Treat these days as missing observations. The file
`coverage.csv` preserves the source daily availability flags independently of events.

## Output checksums

| File | Rows | SHA-256 |
| --- | ---: | --- |
| train.parquet | 48,125 | `2a059e3f8217744b0ff6f691c7a9e5a8df441da5c3685c04056f79b667ddc881` |
| test.parquet | 80,506 | `47eb7aefaa429c1fbf28d9d61ce2f377d5f01dc2b4265642efb70683d7b93f80` |
