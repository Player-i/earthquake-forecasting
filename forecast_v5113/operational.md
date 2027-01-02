# V5.113 operational archive track: necessary provenance, not a forecast score

## Why stop counting and test provenance instead

V5.110's current API found 131 Jan–Oct 2024 event associations only when deleted products were included. V5.112's frozen age proxy reduced that count to 93 (current preferred origin at or before 2024-08-02 23:55 UTC). Neither inventory is an issuance archive, a count of distinct forecasts or a set of target observations. V5.111 is blocked on an independently authorized, content-pinned full inventory and prior-reservation proof. Its original protocol stays unchanged. V5.61 had already found 812 structurally eligible original 30-day windows on previously unlisted later sequences, all with negative update lead. V5.23's earlier seven-day USGS product comparison used a different positive-lead floor, a different target and different panels. Neither should be reinterpreted as a new 30-day result.

The next potentially decisive information is a proof of the original version's **actual existence and public receipt before its own original window**, and completeness of the already-examined reservation set. There is no reason to fetch labels, score or optimize before these checks succeed.

## Public interface evidence and limitations

Official documentation reviewed 2026-12-29:

- [USGS FDSN Event API](https://earthquake.usgs.gov/fdsnws/event/1/): `producttype` filters associated events; `includedeleted` requests deleted events and products, while `includesuperseded` requires a single `eventid` and cannot be combined with `includedeleted`. Start/end times are inclusive. The API is current mutable catalog state, not an atomic historical-release snapshot.
- [Event detail GeoJSON schema](https://earthquake.usgs.gov/earthquakes/feed/v1.0/geojson_detail.php): documents product identities, `updateTime`, version statuses and content metadata, including `lastModified`, length and URL. The documented schema does not promise a historical first-public receipt clock, complete retained version history, `indexTime`, or a content hash. The older ledgers did observe separate published SHA-256 values and index timestamps on some versions; missing fields must remain missing, not be manufactured from the schemas.
- [PDL product specification](https://ghsc.code-pages.usgs.gov/hazdev/pdl/userguide/products/) and [indexer](https://usgs.github.io/pdl/indexer.html): source/type/code names the product; update time distinguishes versions. UPDATE and DELETE must be represented in their actual order; a DELETE can supersede an UPDATE. Producer update time does not by itself establish public availability.
- [PDL architecture and archiving](https://usgs.github.io/pdl/userguide/system_overview.html): creation, notification, retrieval and archiving are distinct operations. Retention is not guaranteed to be indefinite. A future archive attestation needs to establish what was retained and complete, not merely what survives today.
- [Official aftershock forecast product](https://ghsc.code-pages.usgs.gov/hazdev/pdl/userguide/products/known-types/oaf.html) identifies the production `us`/`oaf` product and `forecast.json` and `forecast_data.json` contents. Hash the original bytes separately; a current substitute, JSON reserialization or content timestamp does not authenticate the archived version.
- [USGS forecast schedule](https://earthquake.usgs.gov/data/oaf/schedule.php): forecast generation initiates at the scheduled time and forecasts are issued approximately ten minutes later; additional manual updates can occur. A nominal scheduled hour is not an observed historical timestamp, and the lag gives a plausible reason many older scheduled-window products fail a strict positive-lead rule. Do not shift their windows to force eligibility.
- [USGS event timeline](https://earthquake.usgs.gov/data/timeline/) is a present-day account of product history, not by itself a contemporaneously timestamped public receipt. A historical notification or archive/capture receipt with independently authenticated delivery time, original version binding and public channel semantics could establish availability; we have not obtained such evidence for new cohorts.

## Strict acquisition contract (future separately authorized input only)

1. **Discovery (V5.111 frozen parameters):** FDSN `/fdsnws/event/1/query` GeoJSON, `producttype=oaf`, `includedeleted=true`, exact UTC 2024-01-01T00:00:00 through 2024-10-31T23:59:59.999 inclusive. Reconcile all 131 events from the frozen receipt as canonical IDs and disjoint alias sets. Do not use the 93 proxy count instead of the full inventory or silently accept source drift. If mutable discovery no longer reproduces, record a discrepancy and stop the frozen test. No coordinates, event magnitudes, event descriptions, target labels or probabilities belong in this minimal export. The explicit current preferred origin is a screening field, not original origin proof.
2. **Historical product identity:** separately obtain `eventid=<canonical-or-traced-alias>&includesuperseded=true&format=geojson` (not combined with the discovery flag), with full production and nonproduction UPDATE/DELETE inventory. Cross-check alias mapping, exact `(source,type,code,updateTime)` uniqueness, status casing, original index timestamp and separately published content-hash metadata for the two required files. Correctly decode a published 32-byte SHA-256 representation to 64 hexadecimal digits where supplied. Verify a full signed/attested history across the relevant deadline; public query retention alone cannot prove complete coverage. An unavailable history fails; no guessing, swapping to a newer version, or dropping failed events.
3. **Private sanitized lock:** keep minimum rows outside Git; no raw catalog responses, product payloads, forecast values or event-level target values are acquired by this version. Independently validate the discovered schema and every row, then commit predeclared input hashes and acquisition policy before the real V5.111 screen. A metadata hash binds content but does not authenticate the claim behind it; require provenance, source and receipt semantics separately. If no independently authorized exact lock, V5.111 stays blocked.
4. **Authenticate positive lead before any scoring:** original forecast and technical content must bind to the same exact published version, with separate matching hashes and a pinned, independently checked decoder. Obtain original origin, assimilation cutoff, creation time, and full original window (unchanged) from the authenticated original record. The October 2024 30-day window must satisfy `Oct 1 <= start < end <= Nov 1`, duration exactly 30 days, original cutoff at least 60 days after original origin, cutoff no later than creation no later than producer update; creation age integer days per V5.61. Require original index and independently evidenced public receipt at least 300 seconds before original start, not a scheduled time/current preferred origin/HTTP HEAD/current response receipt. A newer version or DELETE available by that deadline prevents claiming the older version as the active as-issued baseline; uncertain retention/late receipt is ambiguous, not proof that no newer version was public. Retain distinct versions of different source/type/code as distinct products, not more earthquakes. Do not claim publicly received when only the original index time is known. This stricter necessary structural screen is a potential successor check, not a change to the frozen V5.111 score rule.
5. **Prior reservations and physical geometry:** reconcile the union of earlier successful, failed, screened and sealed ledgers (including original aliases and merges) with a privately authenticated source ledger. Exclude all prior aliases. Independently establish non-overlap with prior protected original geometry, target times/windows and any frozen global/regional exclusions; alias clearance alone never establishes this. In particular, respect V5.25 and V5.43's unopened reservations, don't read unseen labels, and trace V5.32 hash-only reservations back to exact authenticated product versions without opening protected target values. V5.66 explicitly requires the V5.25 reservation information before clearing potentially overlapping assessments; see the earlier ledger's release deadline (May 6, 2027). No implication that an October 2024 calendar by itself overlaps a future 2027 target. The physical reservation test must apply to the actual intervals/circles that can overlap.
6. **Only if eligible:** preregister the one unchanged candidate/baseline and exact original matching M3/M4 reporting cells, be sure both models have identical issue-time information and lead time, disjoint calibration/assessment, and calculate integrated per-cell likelihood, paired uncertainty and fixed ablations. Preserve failure if exact historical receipt, complete reservation sets, original semantics or complete release data cannot be attested. Never reinterpret these metadata counts as empirical improvement. No procurement of confidential archives or communication is performed here.

## Executed local metadata floor

Command (local committed metadata ledgers only):

```bash
python - <<'PY'
from forecast_v5113.operational import inventory_floor
r=inventory_floor()
print(r['counts'])
print({k:r[k] for k in ('rows','distinct_event_columns',
  'distinct_local_event_or_alias_identifiers',
  'distinct_pinned_event_or_alias_identifiers','v525_directory_present',
  'physical_overlap_clearance','prior_reservations_complete','assessment_score')})
PY
```

Inspected the explicitly named `manifest.csv`, `screen.csv`, `screen_audit.csv`, `aliases.csv`, and `modern.csv` files for v5.23–70, reading only event/alias metadata fields. Prior pins extracted as literals from the V5.61/65/68 sources and the V5.43 alias hash were checked against the exact existing file bytes. Result:

| Diagnostic | Value |
|---|---:|
| Prior-matching pinned files | 41 |
| Locally unpinned files | 6 |
| Missing files named by those known pins | 0 |
| Pin mismatches | 0 |
| Rows (including repeated ids/versions) | 2,833 |
| Distinct `event` field values | 238 |
| Distinct canonical-or-alias strings across local files | 454 |
| Distinct canonical-or-alias strings in known-pinned files | 318 |
| No ID/alias field (V5.32 hash-only manifest) | 1 |

These aggregates are lower bounds on known identifier strings, **not counts of distinct earthquakes**, and completeness is explicitly false. The `results/v5.25/` directory was absent in this checkout at inspection. V5.59's screen had no identifier rows. Some previously examined or reserved scopes and hash-only rows are not represented by the available aliases. There is no guarantee that a new current alias did not refer to an earlier studied sequence, and no geometric clearance is established. No alias strings/data were exported; no new hashes of model or raw data are stored. No target labels or forecast values were read or scored.

`operational.py` adds a deterministic, offline, necessary-only check for public-receipt/index clocks, original chronology, alias collision, and latest version/DELETE state. A `structure_pass_only` output is never proof of eligibility: the caller must already have externally authenticated all evidence. Twelve focused synthetic unit tests passed (`python -m unittest forecast_v5113.test_operational -q`). No empirical archived-product candidate was scored. The specific blockers remain independently authorized complete reservation geometry/alias provenance and original version/issuance evidence.
