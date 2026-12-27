# V5.77 · Cached V5.74 ISC service-framing repair

V5.74 froze one existing discrepancy cell and received a real ISF2.1 payload
(HTTP 200, 699 bytes) but its strict parser rejected the literal service
preamble `ISC Bulletin` immediately after `DATA_TYPE EVENT ISF2.1`. A metadata-
only inspection showed that the response also appends a service-level
contributor list after the standard ISF STOP terminator. This diagnosis did
not evaluate event/magnitude values, cell membership, pairs, or scores.
Preserve [V5.74 protocol](../forecast_v574/PROTOCOL.md) and failure ledger.

**Only change:** handle the exact framing of the already acquired ISF bytes.
Pin the original 699-byte payload SHA-256
`935a8768afe376e191c85e3ce1c0c0720be492eb92fe2dad9cdac3cd24d6edf3`, original
request URL and HTTP status, and retrieval UTC `2026-12-23T13:19:14.514934+00:00`.
Require exact service preamble, exactly one standalone STOP, and the exact
previously observed contributor footer title and single IDC directory row.
Reject any extra, missing, or altered framing. Remove those known non-event
wrapper lines only; pass each remaining event/origin/magnitude line
byte-for-byte to V5.74's unmodified strict fixed-column parser. No ISF refetch
under any circumstance. Missing or mismatched cache blocks the run.

All V5.74 gates are unchanged. Only if the cached ISF passes the exact
single-event/single-qualifying-pair gate may one XML request at V5.74's
original URL be made, with its previous response digest comparison. Reuse any
existing cached XML and never retry, replace, widen or change query.
If either parsed response fails qualification or cross-format matching, record
the blocker/discordance without using it as a target label. Commit only
aggregate evidence and source hashes, no raw payloads. No skill scores,
retuning, calibration, new cohorts, or independent confirmation claim.
