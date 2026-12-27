# V5.96 — New Zealand 2026 frozen mixture stopped at native mask gate

The fixed 50/50 normalized spatial–magnitude PPE/SUP mixture versus both
identical-count components was preregistered on July–October 2026, new
relative to the GeoNet V5.33 2016–2025 panel and V5.84 early-2026 archive
windows. Pre-assessment 2024 artifacts allow causal static transfer but do
not authenticate an actual operational 2026 issuance. All four independent
source artifacts (two native forecast files, published calibration
catalog, canonical NZ testing nodes) acquired successfully, matching
exact lengths, published archive MD5 and immutable pre-assessment Git
blob identities where applicable. Source digest ledger locked before
values were interpreted.

**No target retrieval or score.** The first frozen native geometry check
rejected the native active spatial mask: ValueError: native active mask
differs from canonical. The canonical mask convention was verified in
the pinned pyCSEP region code. This error does not yet identify whether
PPE flags, native extent or canonical mask differs, or whether SUP has the
same support. Do not silently intersect, change flags, or fill cells.
A separately frozen source-only diagnostic may compare the actual native
masks to the canonical mask and source-documented evaluation region.
Do not parse assessment targets before a new source-backed reporting-cell
gate is locked and passed. No model tuning. Eleven targeted tests passed;
all raw data remain in external cache.
