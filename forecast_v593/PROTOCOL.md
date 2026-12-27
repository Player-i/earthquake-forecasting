# V5.93 — Exact CSEP ZIP central-directory issuance/catalog evidence census

V5.92 froze 447 available days from April 2017 through June 2018. The prior
source member passed V5.85 integrity and V5.91 grid validation, but original
forecast receipt timestamps and matching catalog vintage are still required.
Do not reinterpret nominal dates as submissions. Question: does the complete
pinned official archive inventory contain separately identifiable historical
receipt/log/version evidence and verification-catalog artifacts?

Only HEAD and the exact 65,536-byte terminal range of the same V5.85 Zenodo
archive will be requested. Preserve prior archive size, ETag, Last-Modified
and full tail SHA256; reject a changed archive. Decode ZIP/ZIP64 central
directory via the unchanged V5.79 parser. Verify the exact model member
against V5.79 identity. Record only central-directory member names,
compressed/uncompressed sizes and CRCs (non-event metadata), along with
filename categories. No member payload may be retrieved or parsed. Do not
treat ZIP entry timestamps as original receipt times, or keyword candidates
as proof. In particular a notebook, data publication metadata, forecast name,
or later ZIP creation clock is not historical release evidence.
A zero receipt-like count only establishes absence from named central entries,
not absence from enclosed formats or any other archive. Catalog-like
filename candidates are not proof of exact event-time coverage. No score,
candidate fit, raw catalog or original forecasts will be accessed.

The separate independent public documentation inquiry for source receipt/version
provenance, source code, and verification-catalog availability may examine
metadata, not any result tables or labels. Preserve source links with explicit
uncertainty. V5.43, V5.25, V5.66 and others remain sealed. Pursue a new
independent source only under a separate protocol. No further fitting on
V5.91 panel.

Replay: `python -m forecast_v593.inventory /tmp/v593-inventory.json`.
Standard-library Python and curl; no source cache or member payload.
Unit tests: `python -m unittest forecast_v593.test_inventory`.
