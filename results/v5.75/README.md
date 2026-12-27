# V5.75 — New November weekly assessment blocked by sealed geometry

[Protocol lock](https://github.com/Player-i/earthquake-forecasting/commit/409ab492ad61b099d8568470ea6f646d314ffc1d)
· [Offline proof](audit.json)

**Zero certifiably eligible new windows, no model score.** The original
seven-day decision period allowed by the 28-day maturity margin was
November 12, 2026 08:00 UTC through November 25, 2026 13:00 UTC. This
would have extended V5.68 into a genuinely later target period, with
V5.29 and its frozen mixture compared against actual issued USGS
Reasenberg–Jones forecasts. The candidate and reference could not be
evaluated under the existing protection rules.

The V5.43 manifest contains nine accepted protected decisions. Five
intersect the permitted period:

| Sealed original week start (UTC) | End (UTC) |
|---|---|
| Nov 12 08:00 | Nov 19 08:00 |
| Nov 14 09:00 | Nov 21 09:00 |
| Nov 20 03:00 | Nov 27 03:00 |
| Nov 20 22:00 | Nov 27 22:00 |
| Nov 22 07:00 | Nov 29 07:00 |

The pinned release archive ends its technical observation coverage at
November 10 07:01:19.551 UTC, and contains **zero exact VID matches**
for the nine protected V5.43 releases. The sealed manifest and alias
inventory have exact issue IDs/times but no authenticated original
circle geometry. A preflight attempt to obtain protected issue
information was refused; no returned product contents were inspected,
and no further request was made. Without exact circle geometry each
unknown cell reserves its entire time interval. The union of the five
clipped intervals covers the entire allowed period. In particular,
every possible candidate seven-day window overlaps protected time,
so no candidate can pass the required disjointness check using these
metadata. Earlier target history or buffered spatial tests cannot
relax that mandatory gate. V5.66 begins December 13 and the V5.25
calendar starts December 18; neither makes a November candidate
eligible.

A preliminary non-target current-product discovery suggested potentially
available dual-hash OAF metadata in this calendar band. That uncached
reconnaissance is not a frozen selection, and a product metadata pair
does not establish the original start, region, causal history, or
disjointness. The locked V5.75 checkpoint is the deterministic offline
reservation proof, independent of the changing discovery count.
No candidate or protected issue payload was requested during the
frozen screen; no verification target events were queried. The true
count of physically disjoint eligible cells remains unknown. A score,
performance interval, or forecast advantage cannot be reported.

## Replay

Use the pinned V5.23 archive from its [setup instructions](../v5.23/README.md).
No network is used after restoration and no raw files are committed.
With the pinned archive directory set to `data` and installed
Python/pandas/pytest:

~~~bash
python -m forecast_v575.cohort "$data" > /tmp/v575-audit.json
cmp /tmp/v575-audit.json results/v5.75/audit.json
OAF_ARCHIVE="$data" python -m pytest -q --import-mode=importlib forecast_v575
~~~

The ledger reproduced byte-for-byte and all four tests passed, including
the actual pinned archive and boundary cases for the half-open union.
All earlier manifests remain untouched. Do not infer failure of model
skill from this availability result. The next eligible protected
assessment remains V5.43 after the January 10, 2027 04:00 UTC maturation
gate; V5.66 must mature and clear the separate V5.25 reservations.
