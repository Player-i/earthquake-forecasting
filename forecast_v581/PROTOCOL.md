# V5.81 — Bounded curl transport reproduction of V5.79 original archive acquisition

V5.79's frozen urllib run validated HEAD then timed out on its second HTTP
request, at the central-directory tail (27.227 s, zero body bytes). Earlier
independent metadata probes obtained valid 206 for the tail and the 102-byte
local header. This successor changes transport only; it does not select a model
or date on observed forecast/outcome data. Retain V5.79 failure unchanged.

Reuse V5.79 source URL, archived member ETAS_DROneDayMd2.95_1day.hdf5 and
all pinned object metadata, member offsets/sizes/CRC plus tail and local-header
SHA256. Keep HEAD validations before and after; no forecast rate or target
catalog access, no HDF5 content inspection. No interpretation of derivative
ETAS_DR name, no empirical score, no forecast claims. Enforce same 1 GB response
body and 360-second hard deadline, same 64 MiB maximum request payload range,
no automatic retries or resume, same external output path and cleanup. Source
object identity must remain exact. Use the same original archive DEFLATE/CRC,
raw and compressed size and SHA256 validation. This is retrieval, not a model
iteration or choice conditional on scores.

Transport changes precommitted before requesting the member payload:
- curl CLI 8.14.1, ignore local configuration, no redirects, HTTPS only, no
  content encoding negotiation, previously successful research user agent.
- Request the metadata tail using the literal suffix `Range: bytes=-65536`;
  all other byte ranges remain exact positive ranges. Validate the original
  expected absolute Content-Range, even for the suffix.
- For each request use curl's maximum transfer file size equal to the expected
  response body, connection timeout 10 s, per-request wall deadline at most
  45 s inside global 360 s. Parse HTTP response headers before reading any body;
  refuse non-206, range mismatches, conflicting extra headers, unexpected ETag,
  compression, or redirect. If curl returns nonzero, fail; kill incomplete
  subprocesses and remove partial data. No retry or data fallback in this version.

The primary endpoint remains the exact Zenodo original file object. A HEAD
identity and exact range confirmation are necessary conditions, but not proof
of a member's scientific correctness; no forecast values are read even on
success. Record bytes, stage, elapsed time, transfer metadata, hashes if
verified, failure reason and test status. Never commit extracted HDF5 data.
