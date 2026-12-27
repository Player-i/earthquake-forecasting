# V5.94 — Independent CSEP evaluation catalog identity, provenance only

V5.92 is blocked on actual issuance receipts, not merely availability of
archived rate arrays. V5.93 examines complete original ZIP central-directory
metadata. This independent gate asks whether Bayona et al. 2026
(DOI 10.1038/s41467-026-76243-7) replication sources identify the exact
verification-catalog artifact used by the published comparator.

Preregister only public GitHub commit/tree metadata and two non-data source
objects, plus DOI/capsule metadata. GitHub repository
bayonato89/reproducibility_next_day_california, exact commit
6eacae79d0dcf318b29854b79fb4a7dd565a2546, tree
3b83a6d88341ccdaa083d0b12ef6b82866cf8fac, catalog subtree
c7a0c12e5a753ba6ab2528165e02b33db2ed7fcc. Check full non-truncated tree,
case-sensitive exact catalog artifact identities (Git blob SHA1 and sizes),
source-code identity, and source association to the named
ETAS_DROneDayMd295 model. Only selected source code and README may be
retrieved, no notebooks, rates, catalog bytes, score files or outputs.
Archive catalog is a Python pickle: never unpickle from network or use
unverified arbitrary code. Any future authorized data access must use a
separately audited restrictive parser/isolated environment and immutable
source hashes. No data access under this protocol.

Check DataCite DOI 10.24433/CO.0698383.v1 metadata for the peer-reviewed
capsule and make one metadata-only HEAD probe of the versioned capsule
URL; a public GitHub alternative is not presumed bit-identical to the
peer-reviewed capsule. Distinguish source artifact identity, exact
coverage, physical reporting support and historical release of original
forecasts. Depth <=30 vs [0,30) convention is unresolved; original
forecast terminal numeric sentinel 10.0 denotes open M8.95+ as established
by V5.90. No new score or model, no claim of actual pre-target releases from
Git/DOI retrospective publishing clocks, V5.92 gate stays intact. Do not
open sealed studies. If any source bytes change, fail closed.

Replay `python -m forecast_v594.audit /tmp/v594-audit.json` using Python
standard library. Test `python -m unittest forecast_v594.test_audit`.
Only aggregate/metadata ledger and documentation committed.
