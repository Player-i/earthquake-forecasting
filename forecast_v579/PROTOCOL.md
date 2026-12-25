# V5.79 — Authenticate one original CSEP archive member by bounded byte ranges

Objective: remove the original-rate access blocker in V5.76–V5.78 without
viewing earthquake outcomes or comparing scores. This is a source acquisition
experiment, not a forecasting assessment. Published documentation (Scientific
Data, DOI 10.1038/s41597-025-05766-3; dataset DOI 10.5281/zenodo.15076187)
states that the gridded rate is an expected count per 24-hour forecast bin.
Before any rate access, authenticate the named original archive object.

Predeclared source: `https://zenodo.org/records/15076187/files/Next_day_CSEP_database.zip`.
Observed HEAD 200 identity: 56,449,171,382 bytes, ETag
`"md5:a29fba14b7b2ad3f8f7900ca5e5255d2"`, Last-Modified Tue 15 Sep 2026
02:55:01 GMT. Tail HTTP 206 confirmed; final 65,536 bytes SHA256
`ec4be95ff3e14bdf20105343f866388cd9940b01141fa4191e0ce137b0b58e11`.
ZIP64 central directory has 64 entries; size 7,153 and offset 56,449,164,131.
No target/catalog or forecast values were accessed in this probe.

Select `hdf5_files/ETAS_DROneDayMd2.95_1day.hdf5` as the smallest
operationally feasible named non-synthetic ETAS_DR model in the archive.
Its own identity must be used; it is NOT established that this model equals
the derivative dashboard's unqualified ETAS_DR key. ZIP member DEFLATE (8),
CRC32 `05a9b223`; local header offset 10,353,149,207, header size 102;
compressed payload starts 10,353,149,309, inclusive end 11,292,215,786;
compressed size 939,066,478, uncompressed size 975,242,565. Local header SHA256
`fe57af8a9037386ae65851a3b09da6f56a50cb9a58fe43a52ed50784403ff445`.
The CSEP page describes this exact variant as 2016-07-01 through 2018-06-30
with 18 missing days. Treat that as documentation, not checked day coverage.
The alternative Md3 file is >2.75 GB compressed and is not part of this run.
The publication's `Example_model` is only a conversion template and cannot
substitute for the original forecasts.

Freeze and commit this protocol and acquisition code before requesting any
compressed member payload. Refuse changes in HEAD identity or metadata hashes;
require HTTP 206 and exact Content-Range for every range, refuse mismatching
Content-Length or returned ETag when present. Since observed 206 responses have
no ETag, check the HEAD object identity before and after transfer, not merely
before. Stream only the identified member, with hard 1,000,000,000-byte response
body budget (including tail/header) and 360-second execution limit, using up to
64 MiB ranges and no retries. Stream raw DEFLATE; reject malformed stream,
unexpected source byte count, decompressed size, or CRC32. Compute SHA256 of
both compressed and reconstructed payload. Archive ETag identifies the entire
ZIP, not a cryptographic member checksum; CRC32 is archive-integrity evidence,
not a signed provenance claim. Never request the full 56 GB object.

Store reconstructed HDF5 only outside the research checkout; no catalog,
weights, rates or cache committed. Keep aggregate transfer metadata and hashes,
not values. On failure delete partial output and record stage, bytes, and
specific error, with reproducible script/protocol. A valid HDF5 may only be
opened to inspect schema/metadata in a later source-only step; no observation
or model scores may be computed in this version. Assessment protocol must be
frozen separately before access to forecast values and target catalogs.
