# V5.61 — Previously unlisted USGS mainshock / historical availability audit

## Eligibility only; no new candidate score

V5.59 exhausted the pinned modern-period disjoint monthly screen, and
V5.52's direct current-product queries ended at calendar year 2023.
Before considering a new correction, audit whether the public USGS
ComCat product metadata reveals either older mainshocks or releases
on IDs previously absent from all V5.23–V5.59 reservation manifests
and screens. Do not retrieve verification outcomes, target catalogs,
forecast probability payloads or technical input payloads in this audit.
Keep received discovery and product metadata files outside Git.

Query the FDSN `producttype=oaf` collection for origin dates in each
of 2024-01-01 to 2024-12-01, 2024-12-01 to 2025-12-01, and 2026-01-01
to 2026-08-23. Require a complete declared count and unique event IDs.
The latest mainshock origin cap is conservative for evaluating a
30-day horizon with at least 60 days of history and 28 days of target
maturation by December 18. Preserve the December 2025 embargo.
Exclude already-reserved event IDs in pinned prior metadata, including
all V5.58 reservations, and known aliases. Conservatively omit an
unlisted mainshock whose preferred origin lies in the protected
600-km Southern California cap, in either period. This preliminary
screen is narrower than a complete disjoint-region analysis.

For previously unlisted events, query exact event details with
`includesuperseded=true` and check the official USGS UPDATE entries
for matching forecast.json and forecast_data.json SHA-256 metadata,
index at or after update, at least 60 days' elapsed age from the
discovery mainshock origin, and possible mature target interval
entirely in 2024-12-01–2025-12-01 or 2026-01-01–2026-11-20.
These necessary conditions alone do not establish availability of a
usable forecast at a historical decision deadline.

Cross-reference every such product by event ID, source, code and update
timestamp against the V5.23 pinned archive version table. Read only
metadata and original cell definitions (no score/probability or label
columns). On these sequences count all structurally eligible archived
original M3/M4 paired 30-day windows with actual Reasenberg–Jones
version, published technical data, non-imputed circle, consistent
catalog cutoff, origin and update, exact integer-day age and at least
60 days after the mainshock. Report actual update-to-window-start
lead-time feasibility overall and in the permitted calendar.
An issue indexed after its own update cannot be safely available
before that update. In particular any negative update lead rules out
the historical five-minute indexing deadline without opening labels.

A current-only `producttype=oaf` search need not return a deleted or
superseded-only historical event. As a separate audit of that limitation,
query the original 2018 Anchorage sequence using the two public IDs
`us1000hyfh` and `ak018fcnsk91` and enumerate its superseded OAF UPDATE
entries and complete separate file hashes, without opening payloads.

If no release survives the necessary clock requirement, do not relax
deadlines, do not rebase the probability on a different target horizon,
and do not run an unnecessary overlap/geometry or score analysis.
If a release survives, a later protocol must still authenticate
original file bytes, all contemporaneous clocks, original geometry,
reporting cells and complete disjointness from prior reservations and
sealed aliases before any scoring. Do not infer eligibility from this
metadata screen alone.
