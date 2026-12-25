# V5.85 — Bounded parallel, resumable retrieval of the original CSEP source

V5.83 successfully checked the pinned archive and original member framing,
but timed out on the first single 64 MiB range. Preserve all preceding
ledgers. This experiment changes transport and local checkpointing only,
not the model, bytes selected, units, date, or assessment. No HDF5 parser,
catalog, forecast values, target labels, or scores may be opened.

Use exactly the V5.79 archive URL, archive size/ETag/Last-Modified, ZIP64
tail and local header hashes and bounds, original ETAS_DROneDayMd2.95_1day.hdf5
member, and V5.81 curl exact transport validator. Before any data request,
confirm unchanged archive HEAD, tail SHA, directory/member identity, local
header hash and offset using the prior metadata-only routine. Repeat HEAD
at the end of this invocation prior to checkpoint publication. The range
HTTP checks remain unchanged (206, exact interval/full size, exact optional
range ETag, identity encoding, no redirects, no surplus/truncated bytes).

Use exactly contiguous, nonoverlapping 8 MiB chunks (last shortened), four
concurrent requests per batch, each using its own bounded source and private
staging directory. One request per missing chunk per invocation, no retries.
After the first failed batch, stop further batches, retaining only completely
retrieved and hashed chunks if the pinned post-transfer HEAD succeeds. Reserve
60 seconds for post-HEAD and complete-member assembly within a 720-second
invocation budget; stop scheduling new batches in the final 60 seconds.
Budget at most the original member's compressed size once per invocation,
plus prior metadata and tiny possible surplus checks counted by each source.
No complete-object retrieval; no range outside exact member bounds and metadata.
A later invocation may resume only from the same external cache, matching the
fixed layout and each chunk's length and independently recomputed SHA-256 to
the prior checkpoint ledger; missing or altered checkpoint objects fail closed.
Use private atomic manifest updates after validated post-HEAD, not partial
range bytes. Discard new staging objects if source identity is not revalidated.

External cache is fixed at /tmp/csep-v585-cache, which must be outside the
checkout with no Git ancestor or symlinks. Require sufficient free space for
missing compressed ranges plus raw member before retrieval. Never commit cache,
raw HDF5 or partial bytes. Only aggregate/checkpoint metadata and hashes may be
committed. Cache may disappear across runs and availability is not guaranteed.

Only when every chunk is present, hash-valid, and source identity rechecked,
assemble by exact ordered ranges using the original raw DEFLATE extractor and
verify exact member compressed size, uncompressed size, ZIP CRC32, end-of-stream,
no surplus bytes and report both SHA256 hashes. Store a complete raw output
atomically external to Git. Still no HDF5 structure or values may be parsed.
Any failure reports precise stage, timings, verified chunk availability and
specific error, no fabricated assessment. Acquisition only; a separate locked
protocol is required to authenticate model identity, coverage and scoring.

Reproduce after Git protocol/code freeze:

```sh
python -m forecast_v585.acquire
python -m unittest forecast_v585.test_acquire
```
