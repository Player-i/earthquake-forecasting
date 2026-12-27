# V5.61 — Previously unlisted official mainshocks fail issuance-clock test

**Availability audit only. No forecast score, verification label or raw
technical/forecast payload was accessed.**

Direct USGS FDSN discovery, extending V5.52, returned:

| Origin-date discovery interval | Unique OAF event IDs |
|---|---:|
| January–November 2024 | 0 |
| December 2024–November 2025 | 102 |
| January–August 22, 2026 | 73 |

The latter two discovery responses contained 37 IDs absent from the
existing reservation manifests and screens through V5.59.
Six mainshock origins were conservatively excluded by the protected
600-km Southern California cap. Seven remaining events had no
potentially mature, separately hashed forecast/technical UPDATE pair.
The other **24 sequences** had 661 potentially mature pairs meeting
initial metadata and age constraints. All 661 matched the pinned
archive exactly by event ID, source, code and update timestamp. None
was an additional direct release omitted from the archive.

Across these 24 sequences, the pinned archive contained **812**
structurally eligible M3/M4 original 30-day windows with ≥60 days'
history, original circles and Reasenberg–Jones model. All 812 had
negative update lead (from **−1637.340 to −33.235 seconds** relative
to the original forecast start), and zero could satisfy the five-minute
historical publication deadline. In the permitted calendar alone,
661 structural windows remained, with lead −1637.340 to −33.790
seconds and again zero positive leads. These 661 cell windows and
661 direct metadata pairs are reported separately; identical totals
are not used to infer individual target-cell matching.

This explains why direct mainshock rediscovery does not provide a new
matched monthly test. It is not a mathematical bound on achievable
model skill. Even before a complete prior space-time overlap test,
the necessary release-clock eligibility fails. The audit neither
opens sealed targets nor assumes missing prior geometry is benign.

## Older deleted/superseded products

The current-product discovery query does not imply exhaustive
historical OAF coverage. The 2018 Anchorage event is absent from the
V5.52 annual current-product discovery yet its two official aliases
`us1000hyfh` and `ak018fcnsk91` each returned the same 33 superseded
OAF entries, 31 UPDATE, and zero separate SHA-256 forecast+technical
file pairs. This is another real older sequence for which the current
public metadata cannot authenticate a complete issue-time comparison.
Do not count the two aliases as independent sequences.

## Reproduce

Use the frozen V5.23 data, Python 3.12, NumPy, pandas and curl. The
only inputs apart from pinned metadata columns and prior manifests
are raw public metadata responses cached outside the repository.

```bash
work=$(mktemp -d)
python -m forecast_v561.cohort "$data" "$work" --retrieve > "$work/audit.json"
python -m forecast_v561.cohort "$data" "$work" > "$work/replay.json"
cmp "$work/audit.json" "$work/replay.json"
```

The original cache reproduced the committed [audit.json](audit.json)
byte-for-byte. Fresh responses may have new timestamps, hashes or
different available products. Compare structural results and inspect
changed metadata before any new assessment. Source discovery URLs and
hashes, event IDs and count-only diagnostics are in the JSON ledger;
no raw responses are committed. [Protocol](../../forecast_v561/PROTOCOL.md).

## Independent October 2026 direct-product screen

The separately implemented [modern-period audit](MODERN.md) checked
32 authenticated original products on 13 apparently unreserved IDs.
All product IDs already occur in the pinned archive. Ten failed the
protected California cap, ten failed the conservative date cap, and
the other twelve were publicly indexed after their original target
start (54.483–583.635 seconds late). No additional eligible forecasts;
no label queries or scores. The complete metadata ledger is
[modern.csv](modern.csv).
