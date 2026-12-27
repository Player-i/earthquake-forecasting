# V5.74 · ISF cross-format audit failed closed

[Pre-query protocol](https://github.com/Player-i/earthquake-forecasting/commit/b39bdd84ae1b39548b90da0dcf46ff608872f8d3) · [Response ledger](audit.json)

Requested only the previously examined V5.73 discrepancy cell with the
ISF2 format parameter. The response returned HTTP 200, 699 bytes,
SHA-256 `935a8768afe376e191c85e3ce1c0c0720be492eb92fe2dad9cdac3cd24d6edf3`.
The strict parser failed before matching/classification. An independent
framing inspection found a literal `ISC Bulletin` service preamble
after the ISF2.1 header and an agency-contributor listing after STOP,
neither permitted by our deliberately strict parser. No conditional
XML request or additional cell was opened. No new label or skill score.

Eight synthetic tests passed. Preserve the earlier V5.73 estimates and
the failed acquisition ledger. A syntax-only successor may use exactly
these cached bytes after freezing the service-framing adapter; no
re-fetch of ISF and no relaxed positive-report requirements.

Reproduce offline with the external original cache:
`python -m forecast_v574.provenance /path/to/cache /tmp/v574-replay.json`.
The raw bulletin is deliberately excluded from Git. A fresh retrieval
would be a new vintage and cannot be substituted in this ledger.
